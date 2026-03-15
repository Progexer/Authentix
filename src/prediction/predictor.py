import pandas as pd

from src.feature_engineering.features import (
    engineer_instagram_features,
    engineer_facebook_features,
    engineer_twitter_features,
    classify_score,
    generate_reasons,
)


def _load_model(platform):
    try:
        from src.training.trainer import load_model
        return load_model(platform)
    except Exception:
        return None


def predict(platform: str, profile: dict) -> dict:
    platform = platform.lower()

    # Step 1 — Feature engineering using formulas
    if platform == "instagram":
        features = engineer_instagram_features(profile)
    elif platform == "facebook":
        features = engineer_facebook_features(profile)
    elif platform == "twitter":
        features = engineer_twitter_features(profile)
    else:
        raise ValueError(f"Unsupported platform: {platform}")

    # Step 2 — Formula suspicion score (absolute thresholds, always correct)
    rule_score = features.get("suspicion_score", 0.5)

    # Step 3 — ML model prediction
    ml_score   = None
    model_data = _load_model(platform)

    if model_data:
        model     = model_data["model"]
        scaler    = model_data["scaler"]
        feat_cols = model_data["features"]
        accuracy  = model_data.get("accuracy", None)
        X         = pd.DataFrame([[features.get(f, 0) for f in feat_cols]], columns=feat_cols)
        X_sc      = scaler.transform(X)
        proba     = model.predict_proba(X_sc)[0]
        ml_score  = float(proba[1]) if len(proba) > 1 else float(proba[0])
    else:
        accuracy  = None

    # Step 4 — Final score calculation
    # If formula is very confident → trust it fully (handles influencers correctly)
    # If formula is uncertain → blend with ML model
    if rule_score <= 0.05:
        # Formula says clearly REAL (influencer, verified, high followers etc.)
        final_score = rule_score
    elif rule_score >= 0.90:
        # Formula says clearly FAKE (bot pattern)
        final_score = rule_score
    elif ml_score is not None:
        # Blend: formula 40% + ML 60%
        final_score = 0.40 * rule_score + 0.60 * ml_score
    else:
        # No ML model — use formula only
        final_score = rule_score

    final_score = round(min(1.0, max(0.0, final_score)), 4)

    # Step 5 — Classify and build result
    fake_pct = round(final_score * 100, 1)
    real_pct = round(100 - fake_pct, 1)
    status   = classify_score(fake_pct)
    reasons  = generate_reasons(platform, features, fake_pct)

    return {
        "username":       profile.get("username", "unknown"),
        "platform":       platform,
        "trust_score":    real_pct,
        "fake_pct":       fake_pct,
        "real_pct":       real_pct,
        "status":         status,
        "reasons":        reasons,
        "features":       features,
        "ml_model_used":  ml_score is not None,
        "model_accuracy": accuracy,
    }


def batch_predict(platform: str, profiles: list) -> list:
    return [predict(platform, p) for p in profiles]