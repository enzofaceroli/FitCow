import torch
import pandas as pd
import numpy as np
import os
from sklearn.utils.class_weight import compute_class_weight

from data_loader.data_loader import get_fitcow_loaders

from tests.tests import TESTS

from models.models import (
    build_dinov2,
    build_convnext_tiny,
    build_vit_tiny
)

from utils.train import train_model
from utils.evaluate import evaluate_model
from utils.plots import plot_confusion_matrix, plot_training_curves
from utils.logger import log_test

def get_model(exp_config, num_classes, method):
    models = {
        "dinov2": build_dinov2,
        "convnext_tiny": build_convnext_tiny,
        "vit_tiny": build_vit_tiny
    }

    model_name = exp_config["model"]
    freeze_backbone = exp_config["freeze_backbone"]

    if model_name not in models:
        raise ValueError(f"Modelo não reconhecido: {model_name}")

    return models[model_name](num_classes, freeze_backbone, method)

def main():
    os.makedirs("JBCS_results/results.csv", exist_ok=True)

    dataset_path = "assets/Dataset"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")

    class_map = {
        0: "2.5",
        1: "3.0",
        2: "3.5",
        3: "4.0",
        4: "4.5"
    }
    
    class_to_idx = {
        '2.5': 0,
        '3.0': 1,
        '3.5': 2,
        '4.0': 3,
        '4.5': 4
    }

    df = pd.read_csv("assets/fitcow_label.csv")

    for exp in TESTS:
        exp_name = (
            f"{exp.get('method', 'none')}_"
            f"{exp['model']}_"
            f"bs{exp['batch_size']}_"
            f"lr{exp['learning_rate']}_"
            f"epochs{exp['epochs']}"
        )

        print(f"Experiment: {exp_name}")

        fold_accs = []
        fold_maes = []
        fold_losses = []
        fold_f1s = []

        global_acc_history = {}
        global_mae_history = {}
        global_loss_history = {}
        global_f1_history = {}

        global_eval_acc_history = {}
        global_eval_mae_history = {}
        global_eval_loss_history = {}
        global_eval_f1_history = {}

        global_cm = np.zeros((5, 5), dtype=int)
        
        base_path = f"JBCS_results/{exp['freeze_backbone']}/{exp['method']}/{exp['model']}/{exp_name}"
    
        os.makedirs(base_path, exist_ok=True)
        os.makedirs(f"{base_path}/weights", exist_ok=True)
        os.makedirs(f"{base_path}/plots", exist_ok=True)
        
        weights_path = f"{base_path}/weights"
        cm_path = f"{base_path}/confusion_matrix.pdf"
        graph_path = f"{base_path}/plots"
        csv_path = f"{base_path}/result_table.csv"

        for fold in range(1, 6):
            train_df = df[df["fold"] != fold]
            test_df = df[df["fold"] == fold]

            train_loader, test_loader = get_fitcow_loaders(
                train_df=train_df,
                test_df=test_df,
                dataset_path=dataset_path,
                batch_size=exp["batch_size"],
                augment=exp["augmentation"]
            )

            model = get_model(exp, num_classes=5, method=exp.get("method", None))
            model.to(device)

            train_labels = train_df['class'].astype(str).map(class_to_idx)

            calc_weights = compute_class_weight(
                class_weight='balanced',
                classes=np.unique(train_labels),
                y=train_labels
            )
            
            tensor_weights = torch.tensor(calc_weights, dtype=torch.float).to(device)
            tensor_weights = tensor_weights / tensor_weights.sum()
            tensor_weights *= len(tensor_weights)
            tensor_weights = tensor_weights.to(device)
            
            criterion = None

            if exp.get("method") is None:
                criterion = torch.nn.CrossEntropyLoss(weight=tensor_weights)

            freeze_backbone = exp["freeze_backbone"]

            if freeze_backbone is True:
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=exp["learning_rate"],
                    weight_decay=1e-4
                )

            elif freeze_backbone is False:
                late_params = [
                    p for p in model.late_layers.parameters()
                    if p.requires_grad
                ]

                head_params = [
                    p for p in model.head.parameters()
                    if p.requires_grad
                ]

                excluded = {id(p) for p in late_params + head_params}

                early_params = [
                    p for p in model.parameters()
                    if p.requires_grad and id(p) not in excluded
                ]

                optimizer = torch.optim.AdamW([
                    {"params": early_params, "lr": 5e-6},
                    {"params": late_params, "lr": 2e-5},
                    {"params": head_params, "lr": 1e-3},
                ], weight_decay=1e-2)

            elif freeze_backbone == "partial":
                optimizer = torch.optim.AdamW([
                    {
                        "params": [p for p in model.late_layers.parameters() if p.requires_grad],
                        "lr": 2e-5
                    },
                    {
                        "params": [p for p in model.head.parameters() if p.requires_grad],
                        "lr": 1e-3
                    },
                ], weight_decay=1e-2)

            else:
                raise ValueError(f"freeze_backbone inválido: {freeze_backbone}")

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=exp["epochs"],
                eta_min=0
            )

            (
                acc_history,
                mae_history,
                loss_history,
                f1_history,
                eval_acc_history,
                eval_mae_history,
                eval_loss_history,
                eval_f1_history
            ) = train_model(
                model=model,
                train_loader=train_loader,
                test_loader=test_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                scheduler=scheduler,
                tensor_weights=tensor_weights,
                method=exp.get("method", None),
                epochs=exp["epochs"]
            )

            global_acc_history[fold] = acc_history
            global_mae_history[fold] = mae_history
            global_loss_history[fold] = loss_history
            global_f1_history[fold] = f1_history

            global_eval_acc_history[fold] = eval_acc_history
            global_eval_mae_history[fold] = eval_mae_history
            global_eval_loss_history[fold] = eval_loss_history
            global_eval_f1_history[fold] = eval_f1_history

            acc, mae, macro_f1, cm, final_eval_loss = evaluate_model(
                model=model,
                test_loader=test_loader,
                criterion=criterion,
                device=device,
                method=exp.get("method", None),
            )
            
            torch.save(
                model.state_dict(),
                f"{weights_path}/fold{fold}.pt"
            )

            print(
                f"Fold {fold} results:\n"
                f"Acc = {acc:.2f}%\n"
                f"Macro F1 = {macro_f1:.4f}\n"
                f"MAE = {mae:.4f}\n"
                f"Loss = {final_eval_loss:.4f}"
            )

            fold_accs.append(acc)
            fold_maes.append(mae)
            fold_losses.append(final_eval_loss)
            fold_f1s.append(macro_f1)

            global_cm += cm

        mean_acc = np.mean(fold_accs)
        std_acc = np.std(fold_accs)

        mean_f1 = np.mean(fold_f1s)  
        std_f1 = np.std(fold_f1s)
        
        mean_mae = np.mean(fold_maes)
        std_mae = np.std(fold_maes)

        mean_loss = np.mean(fold_losses)
        std_loss = np.std(fold_losses)

        global_class_acc = (np.diag(global_cm) / np.maximum(global_cm.sum(axis=1), 1)) * 100

        print(f"Experiment {exp_name} results:")
        print(f"Accuracy: {mean_acc:.2f} ± {std_acc:.3f}")
        print(f"Macro F1: {mean_f1:.4f} ± {std_f1:.4f}")  
        print(f"MAE: {mean_mae:.4f} ± {std_mae:.4f}")
        print(f"Loss: {mean_loss:.4f} ± {std_loss:.4f}")
        print("Aggregated Class Accuracy:")  
        for idx, c_name in class_map.items():
            print(f"  Class {c_name}: {global_class_acc[idx]:.2f}%")

        class_names = list(class_map.values())

        log_data = {
            "experiment_name": exp_name,
            "model": exp["model"],
            "method": exp.get("method", "none"),
            "freeze_backbone": exp["freeze_backbone"],
            "batch_size": exp["batch_size"],
            "learning_rate": exp["learning_rate"],
            "epochs": exp["epochs"],
            "augmentation": exp["augmentation"],
            "mean_accuracy": f"{mean_acc:.4f}",
            "std_accuracy": f"{std_acc:.4f}",
            "mean_macro_f1": f"{mean_f1:.4f}",
            "std_macro_f1": f"{std_f1:.4f}",
            "mean_mae": f"{mean_mae:.4f}",
            "std_mae": f"{std_mae:.4f}",
            "mean_loss": f"{mean_loss:.4f}",
            "std_loss": f"{std_loss:.4f}"
        }

        for idx, c_name in class_map.items():
            log_data[f"class_{c_name}_acc"] = f"{global_class_acc[idx]:.4f}"

        for i in range(5):
            log_data[f"fold_{i+1}_acc"] = f"{fold_accs[i]:.4f}"
            log_data[f"fold_{i+1}_macro_f1"] = f"{fold_f1s[i]:.4f}"
            log_data[f"fold_{i+1}_mae"] = f"{fold_maes[i]:.4f}"
            log_data[f"fold_{i+1}_loss"] = f"{fold_losses[i]:.4f}"

        log_test(
            csv_path=csv_path,
            data=log_data
        )
        
        if exp["freeze_backbone"] is True:
            pd.DataFrame([log_data]).to_csv(
                "JBCS_results/results.csv",
                mode="a",
                header=not os.path.exists("JBCS_results/results.csv"),
                index=False
            )

        plot_confusion_matrix(global_cm, class_names, cm_path)

        plot_training_curves(
            global_acc_history,
            global_mae_history,
            global_loss_history,
            global_f1_history,
            global_eval_acc_history,
            global_eval_mae_history,
            global_eval_loss_history,
            global_eval_f1_history,
            graph_path
        )

if __name__ == "__main__":
    main()