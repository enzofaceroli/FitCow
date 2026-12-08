TESTS = [
    {
        "model": "convnext_tiny",
        "batch_size": 8,
        "learning_rate": 1e-4,
        "epochs": 30,
        "freeze_backbone": False,
        "augmentation": True,
        "method": None
    },
    #     {
    #     "model": "convnext_tiny",
    #     "batch_size": 8,
    #     "learning_rate": 1e-4,
    #     "epochs": 30,
    #     "freeze_backbone": False,
    #     "augmentation": True,
    #     "method": "coral"
    # },
    #     {
    #     "model": "convnext_tiny",
    #     "batch_size": 8,
    #     "learning_rate": 1e-4,
    #     "epochs": 30,
    #     "freeze_backbone": False,
    #     "augmentation": True,
    #     "method": "corn"
    # },    
]