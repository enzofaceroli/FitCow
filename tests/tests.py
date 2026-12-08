TESTS = [
    {
        "model": "convnext_tiny",
        "batch_size": 8,
        "learning_rate": 1e-4,
        "epochs": 60,
        "freeze_backbone": True,
        "augmentation": True,
        "method": None
    },  
    {
        "model": "convnext_tiny",
        "batch_size": 8,
        "learning_rate": 1e-4,
        "epochs": 60,
        "freeze_backbone": True,
        "augmentation": True,
        "method": "coral"
    },  
    {
        "model": "convnext_tiny",
        "batch_size": 8,
        "learning_rate": 1e-4,
        "epochs": 60,
        "freeze_backbone": True,
        "augmentation": True,
        "method": "corn"
    },    
    
    
    # {
    #     "model": "convnext_tiny",
    #     "batch_size": 8,
    #     "learning_rate": 1e-4,
    #     "epochs": 30,
    #     "freeze_backbone": False,
    #     "augmentation": True,
    #     "method": None
    # },  
    # {
    #     "model": "convnext_tiny",
    #     "batch_size": 8,
    #     "learning_rate": 1e-4,
    #     "epochs": 30,
    #     "freeze_backbone": False,
    #     "augmentation": True,
    #     "method": "coral"
    # },  
    # {
    #     "model": "convnext_tiny",
    #     "batch_size": 8,
    #     "learning_rate": 1e-4,
    #     "epochs": 30,
    #     "freeze_backbone": False,
    #     "augmentation": True,
    #     "method": "corn"
    # },   
]