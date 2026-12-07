
import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.utils.class_weight import compute_class_weight

from data_loader.data_loader import get_fitcow_loaders
from models.models import (
    build_dinov2,
    build_convnext_tiny,
    build_vit_tiny,
    build_efficientnetv2
)
from utils.train import train_model
from utils.evaluate import evaluate_model
from utils.plots import plot_confusion_matrix, plot_training_curves
from utils.logger import log_test


# =====================================================================
# CONFIGURAÇÕES DA FASE 2
# =====================================================================

CONFIG = {
    "dataset_path": "assets/Dataset",
    "csv_path": "assets/fitcow_label.csv",
    "batch_size": 8,
    "epochs": 20,
    "learning_rate": 1e-3,
    "weight_decay": 2e-2,
    "augmentation": True,
}


def get_model(model_name, num_classes, method):
    models = {
        "dinov2": build_dinov2,
        "convnext_tiny": build_convnext_tiny,
        "vit_tiny": build_vit_tiny,
        "efficientnet_v2_s": build_efficientnetv2
    }

    if model_name not in models:
        raise ValueError(f"Modelo não reconhecido: {model_name}")

    return models[model_name](
        num_classes,
        freeze_backbone=False,
        method=method
    )


def get_classifier_module(model):
    for attr in ["classifier", "fc", "head"]:
        if hasattr(model, attr):
            return getattr(model, attr)

    raise AttributeError(
        "Não foi possível localizar a cabeça (classifier/fc/head) no modelo."
    )


def prepare_phase2_model(model, checkpoint_path, device):
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)

    for param in model.parameters():
        param.requires_grad = False

    head = get_classifier_module(model)
    target_head = head[-1] if isinstance(head, nn.Sequential) else head

    for module in target_head.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

            module.weight.requires_grad = True

            if module.bias is not None:
                module.bias.requires_grad = True

    for name, param in target_head.named_parameters():
        if "bias" in name:
            nn.init.zeros_(param)

        param.requires_grad = True

    model.to(device)

    return model


def build_sqrt_balanced_loader(
    base_train_loader,
    train_df,
    class_to_idx,
    batch_size
):
    labels = train_df["class"].astype(str).map(class_to_idx).values

    class_counts = np.bincount(
        labels,
        minlength=len(class_to_idx)
    )

    class_weights = np.where(
        class_counts > 0,
        1.0 / np.sqrt(class_counts),
        0.0
    )

    sample_weights = class_weights[labels]

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )

    return DataLoader(
        dataset=base_train_loader.dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=getattr(base_train_loader, "num_workers", 0),
        pin_memory=getattr(base_train_loader, "pin_memory", False)
    )


def run_phase2_experiment(
    freeze_backbone,
    method,
    model_name,
    phase1_experiment_name,
    phase1_weights_dir,
    df,
    class_map,
    class_to_idx,
    device,
    results_path
):
    batch_size = CONFIG["batch_size"]
    epochs = CONFIG["epochs"]
    lr = CONFIG["learning_rate"]
    weight_decay = CONFIG["weight_decay"]
    augment = CONFIG["augmentation"]

    method_name = "none" if method is None else str(method)

    exp_name = (
        f"{method_name}_model_{model_name}_"
        f"phase1_{phase1_experiment_name}_"
        f"phase2_bs{batch_size}_lr{lr}_epochs{epochs}"
    )

    base_path = (
        f"phase2_results/{freeze_backbone}/"
        f"{method_name}/{model_name}/{exp_name}"
    )

    weights_path = f"{base_path}/weights"
    cm_path = f"{base_path}/confusion_matrix.pdf"
    graph_path = f"{base_path}/plots"
    csv_path = f"{base_path}/result_table.csv"

    print(f"\nIniciando Fase 2:")
    print(f"Modelo: {model_name}")
    print(f"Método: {method_name}")
    print(f"Freeze backbone: {freeze_backbone}")
    print(f"Experimento: {phase1_experiment_name}")
    print(f"Experiment: {exp_name}")

    os.makedirs(weights_path, exist_ok=True)
    os.makedirs(graph_path, exist_ok=True)

    fold_accs = []
    fold_maes = []
    fold_losses = []

    global_acc_history = {}
    global_mae_history = {}
    global_loss_history = {}

    global_eval_acc_history = {}
    global_eval_mae_history = {}
    global_eval_loss_history = {}

    global_cm = np.zeros((5, 5), dtype=int)

    for fold in range(1, 6):

        ckpt_file = os.path.join(
            phase1_weights_dir,
            f"fold{fold}.pt"
        )

        train_df = df[df["fold"] != fold].reset_index(drop=True)
        test_df = df[df["fold"] == fold].reset_index(drop=True)

        raw_train_loader, test_loader = get_fitcow_loaders(
            train_df=train_df,
            test_df=test_df,
            dataset_path=CONFIG["dataset_path"],
            batch_size=batch_size,
            augment=augment
        )

        train_loader = build_sqrt_balanced_loader(
            base_train_loader=raw_train_loader,
            train_df=train_df,
            class_to_idx=class_to_idx,
            batch_size=batch_size
        )

        model = get_model(
            model_name=model_name,
            num_classes=5,
            method=method
        )

        model = prepare_phase2_model(
            model,
            ckpt_file,
            device
        )

        # Mantém estatísticas de BatchNorm/LayerNorm do backbone congeladas
        model.eval()

        head = get_classifier_module(model)
        target_head = head[-1] if isinstance(head, nn.Sequential) else head
        target_head.train()

        train_labels = train_df["class"].astype(str).map(class_to_idx)

        calc_weights = compute_class_weight(
            class_weight="balanced",
            classes=np.unique(train_labels),
            y=train_labels
        )

        tensor_weights = torch.tensor(
            calc_weights,
            dtype=torch.float,
            device=device
        )

        tensor_weights = (
            tensor_weights / tensor_weights.sum()
        ) * len(tensor_weights)

        criterion = None

        if method is None or method == "none":
            criterion = nn.CrossEntropyLoss(weight=tensor_weights)

        decay_params = [
            p for n, p in target_head.named_parameters()
            if p.requires_grad and "bias" not in n
        ]

        no_decay_params = [
            p for n, p in target_head.named_parameters()
            if p.requires_grad and "bias" in n
        ]

        optimizer = torch.optim.AdamW([
            {
                "params": decay_params,
                "lr": lr,
                "weight_decay": weight_decay
            },
            {
                "params": no_decay_params,
                "lr": lr,
                "weight_decay": 0.0
            }
        ])

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=1e-5
        )

        (
            acc_history,
            mae_history,
            loss_history,
            eval_acc_history,
            eval_mae_history,
            eval_loss_history
        ) = train_model(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            tensor_weights=tensor_weights,
            scheduler=scheduler,
            method=method,
            epochs=epochs
        )

        global_acc_history[fold] = acc_history
        global_mae_history[fold] = mae_history
        global_loss_history[fold] = loss_history

        global_eval_acc_history[fold] = eval_acc_history
        global_eval_mae_history[fold] = eval_mae_history
        global_eval_loss_history[fold] = eval_loss_history

        acc, mae, cm, final_eval_loss = evaluate_model(
            model=model,
            test_loader=test_loader,
            criterion=criterion,
            device=device,
            method=method
        )

        torch.save(
            model.state_dict(),
            f"{weights_path}/fold{fold}.pt"
        )

        print(
            f"Fold {fold} results:\n"
            f"Acc = {acc:.2f}%\n"
            f"MAE = {mae:.4f}\n"
            f"Loss = {final_eval_loss:.4f}"
        )

        fold_accs.append(acc)
        fold_maes.append(mae)
        fold_losses.append(final_eval_loss)

        global_cm += cm

    mean_acc = np.mean(fold_accs)
    std_acc = np.std(fold_accs)

    mean_mae = np.mean(fold_maes)
    std_mae = np.std(fold_maes)

    mean_loss = np.mean(fold_losses)
    std_loss = np.std(fold_losses)

    print(f"\nExperiment {exp_name} results:")
    print(f"Accuracy: {mean_acc:.2f} ± {std_acc:.3f}")
    print(f"MAE: {mean_mae:.4f} ± {std_mae:.4f}")
    print(f"Loss: {mean_loss:.4f} ± {std_loss:.4f}")

    class_names = list(class_map.values())

    log_data = {
        "experiment_name": exp_name,
        "model": model_name,
        "method": method,
        "freeze_backbone": freeze_backbone,
        "batch_size": batch_size,
        "learning_rate": lr,
        "epochs": epochs,
        "augmentation": augment,
        "mean_accuracy": f"{mean_acc:.4f}",
        "std_accuracy": f"{std_acc:.4f}",
        "mean_mae": f"{mean_mae:.4f}",
        "std_mae": f"{std_mae:.4f}",
        "mean_loss": f"{mean_loss:.4f}",
        "std_loss": f"{std_loss:.4f}"
    }

    for i in range(5):
        log_data[f"fold_{i+1}_acc"] = f"{fold_accs[i]:.4f}"
        log_data[f"fold_{i+1}_mae"] = f"{fold_maes[i]:.4f}"
        log_data[f"fold_{i+1}_loss"] = f"{fold_losses[i]:.4f}"

    log_test(csv_path=csv_path, data=log_data)

    plot_confusion_matrix(
        global_cm,
        class_names,
        cm_path
    )

    plot_training_curves(
        global_acc_history,
        global_mae_history,
        global_loss_history,
        global_eval_acc_history,
        global_eval_mae_history,
        global_eval_loss_history,
        graph_path
    )

    pd.DataFrame([log_data]).to_csv(
        results_path,
        mode="a",
        header=not os.path.exists(results_path),
        index=False
    )

    print(f"Resultado registrado: {exp_name}")


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    class_map = {
        0: "2.5",
        1: "3.0",
        2: "3.5",
        3: "4.0",
        4: "4.5"
    }

    class_to_idx = {
        "2.5": 0,
        "3.0": 1,
        "3.5": 2,
        "4.0": 3,
        "4.5": 4
    }

    results_path = "JBCS_Results/results.csv"

    os.makedirs("JBCS_Results", exist_ok=True)

    df = pd.read_csv(CONFIG["csv_path"])

    # Percorre os experimentos com backbone False e partial
    for freeze_folder in ["False", "partial"]:

        freeze_dir = os.path.join(
            "JBCS_Results",
            freeze_folder
        )

        if not os.path.isdir(freeze_dir):
            continue

        freeze_backbone = (
            False if freeze_folder == "False" else "partial"
        )

        for method_folder in os.listdir(freeze_dir):

            method_dir = os.path.join(
                freeze_dir,
                method_folder
            )

            if not os.path.isdir(method_dir):
                continue

            method = (
                None
                if method_folder.lower() in ["none", "null"]
                else method_folder
            )

            for model_name in os.listdir(method_dir):

                model_dir = os.path.join(
                    method_dir,
                    model_name
                )

                if not os.path.isdir(model_dir):
                    continue

                for phase1_experiment_name in os.listdir(model_dir):

                    phase1_dir = os.path.join(
                        model_dir,
                        phase1_experiment_name
                    )

                    phase1_weights_dir = os.path.join(
                        phase1_dir,
                        "weights"
                    )

                    if not os.path.isdir(phase1_weights_dir):
                        continue

                    # Verifica se os cinco checkpoints existem
                    if not all(
                        os.path.exists(
                            os.path.join(
                                phase1_weights_dir,
                                f"fold{i}.pt"
                            )
                        )
                        for i in range(1, 6)
                    ):
                        print(
                            f"Checkpoints incompletos: "
                            f"{phase1_experiment_name}"
                        )
                        continue

                    # Verifica se o modelo, método e freeze já foram concluídos
                    if os.path.exists(results_path):

                        results_df = pd.read_csv(results_path)

                        completed = (
                            (results_df["model"].astype(str) == model_name)
                            & (
                                results_df["method"]
                                .fillna("none")
                                .astype(str)
                                .str.lower()
                                == ("none" if method is None else str(method).lower())
                            )
                            & (
                                results_df["freeze_backbone"]
                                .astype(str)
                                .str.lower()
                                == str(freeze_backbone).lower()
                            )
                        ).any()

                        if completed:
                            print(
                                f"Já concluído: "
                                f"{model_name} | "
                                f"{method} | "
                                f"{freeze_backbone}"
                            )
                            continue

                    run_phase2_experiment(
                        freeze_backbone=freeze_backbone,
                        method=method,
                        model_name=model_name,
                        phase1_experiment_name=phase1_experiment_name,
                        phase1_weights_dir=phase1_weights_dir,
                        df=df,
                        class_map=class_map,
                        class_to_idx=class_to_idx,
                        device=device,
                        results_path=results_path
                    )


if __name__ == "__main__":
    main()
