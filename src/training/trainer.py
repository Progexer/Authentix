import os
import joblib

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models"))

PLATFORM_CONFIG = {
    "instagram": "instagram_model.pkl",
    "facebook":  "facebook_model.pkl",
    "twitter":   "twitter_model.pkl",
}


def load_model(platform: str):
    """
    Load trained model, scaler and features for a given platform.

    Returns dict with keys:
        model    — trained RandomForest
        scaler   — fitted MinMaxScaler
        features — list of feature column names
        accuracy — model accuracy on test set
        f1       — model F1 score on test set
    """
    platform = platform.lower()

    if platform not in PLATFORM_CONFIG:
        raise ValueError(f"Unknown platform: {platform}. Choose from: instagram, facebook, twitter")

    model_file = PLATFORM_CONFIG[platform]
    model_path = os.path.join(MODELS_DIR, model_file)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            f"Please run: python train_models.py"
        )

    return joblib.load(model_path)