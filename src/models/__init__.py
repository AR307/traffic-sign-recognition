from src.models.cnn import TrafficSignCNN
from src.models.multiscale_cnn import MultiScaleCNN
from src.utils import NUM_CLASSES


def build_model(cfg: dict):
    if cfg["model"] == "cnn":
        return TrafficSignCNN(NUM_CLASSES, cfg.get("dropout", 0.3))
    if cfg["model"] == "multiscale_cnn":
        return MultiScaleCNN(NUM_CLASSES, cfg.get("dropout", 0.3))
    if cfg["model"] == "myresnet":
        from src.models.my_resnet import MyResNet
        return MyResNet(
            NUM_CLASSES,
            widths=tuple(cfg.get("resnet_widths", (32, 64, 128))),
            blocks=tuple(cfg.get("resnet_blocks", (2, 2, 2))),
            residual=cfg.get("residual", True),
            se=cfg.get("se", False),
            dropout=float(cfg.get("resnet_dropout", 0.0)),
        )
    raise ValueError(f"Unknown model: {cfg['model']}")


def get_gradcam_layer(model, cfg: dict = None):
    """Layer whose activations / gradients Grad-CAM uses.

    Every model exposes a `gradcam_layer` property: the output of its last convolutional
    stage, before global pooling (12x12 for a 48x48 input in all models).
    """
    return model.gradcam_layer
