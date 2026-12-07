TESTS = [
    {
        "model": "vit_tiny",
        "batch_size": 8,
        "learning_rate": 1e-4,
        "epochs": 45,
        "freeze_backbone": True,
        "augmentation": True,
        "method": "coral"
    }
    # {
    #     "model": "convnext_tiny",
    #     "batch_size": 8,
    #     "learning_rate": 1e-4,
    #     "epochs": 30,
    #     "freeze_backbone": True,
    #     "augmentation": True,
    #     "method": "coral"
    # },
    # {
    #     "model": "dinov2",
    #     "batch_size": 8,
    #     "learning_rate": 1e-4,
    #     "epochs": 30,
    #     "freeze_backbone": True,
    #     "augmentation": True,
    #     "method": "coral"
    # }
]