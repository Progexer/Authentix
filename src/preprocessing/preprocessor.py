import pandas as pd
import numpy as np


def handle_missing(df):
    """Fill missing numeric values with median, text with empty string."""
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna("")
    return df


def encode_booleans(df):
    """Convert True/False columns to 1/0."""
    for col in df.columns:
        if df[col].dtype == bool:
            df[col] = df[col].astype(int)
        elif df[col].dtype == object and df[col].nunique() == 2:
            df[col] = df[col].map({"True":1,"False":0,True:1,False:0}).fillna(0).astype(int)
    return df


def preprocess_instagram(df):
    """
    Cleans instagram_dataset.csv
    Keeps: followers, following, posts, profile_pic, joined_recently, private
    Adds : follower_ratio, posts_per_follow (computed — not saved to CSV)
    """
    df = handle_missing(df)
    df = encode_booleans(df)

    # Compute formula-based features in memory only
    df["follower_ratio"]   = df["followers"] / (df["following"] + 1)
    df["posts_per_follow"] = df["posts"]     / (df["following"] + 1)

    keep = ["followers", "following", "posts", "profile_pic",
            "joined_recently", "private", "follower_ratio",
            "posts_per_follow", "fake"]

    return df[[c for c in keep if c in df.columns]]


def preprocess_facebook(df):
    """
    Cleans facebook.csv
    Keeps all original columns + adds profile_completeness formula
    """
    df = handle_missing(df)
    df = encode_booleans(df)

    # Profile completeness formula
    df["profile_completeness"] = (
        df["has_profile_pic"].clip(0,1)               * 0.35 +
        (df["bio_length"].clip(0,150) / 150)          * 0.30 +
        df["verified"].clip(0,1)                      * 0.20 +
        (1 - df["suspicious_links_in_bio"].clip(0,1)) * 0.15
    )

    keep = ["has_profile_pic", "bio_length", "followers", "following",
            "follower_following_ratio", "account_age_days", "posts",
            "posts_per_day", "verified", "suspicious_links_in_bio",
            "username_randomness", "username_length",
            "profile_completeness", "fake"]

    return df[[c for c in keep if c in df.columns]]


def preprocess_twitter(df):
    """
    Cleans twitter.csv
    Renames columns, computes username_randomness,
    account_age_days, hashtag_count, engagement_rate
    """
    from datetime import datetime

    df = df.rename(columns={
        "Username":       "username",
        "Follower Count": "followers",
        "Verified":       "verified",
        "Retweet Count":  "retweet_count",
        "Mention Count":  "mention_count",
        "Created At":     "created_at",
        "Tweet":          "tweet_text",
        "Hashtags":       "hashtags",
    })

    # Username randomness formula
    def usr_rand(u):
        if not isinstance(u, str) or len(u) < 2: return 0.5
        u = u.lower()
        dr = sum(c.isdigit() for c in u) / len(u)
        al = sum(c.isalpha() for c in u)
        vr = sum(c in "aeiou" for c in u if c.isalpha()) / max(1, al)
        return round(min(1.0, dr*0.5 + (1-vr)*0.3 + (u.count("_")/len(u))*0.2), 4)

    # Account age formula
    def parse_age(d):
        try: return max(1,(datetime.now()-pd.to_datetime(d).to_pydatetime().replace(tzinfo=None)).days)
        except: return 365

    # Hashtag count formula
    def cnt_ht(h):
        return 0 if pd.isna(h) or str(h).strip() == "" else len(str(h).strip().split())

    df["username_randomness"] = df["username"].apply(usr_rand)
    df["account_age_days"]    = df["created_at"].apply(parse_age)
    df["hashtag_count"]       = df["hashtags"].apply(cnt_ht)
    df["tweet_length"]        = df["tweet_text"].fillna("").apply(len)
    df["verified"]            = df["verified"].map({True:1,False:0}).fillna(0)
    df["followers"]           = df["followers"].fillna(0)
    df["retweet_count"]       = df["retweet_count"].fillna(0)
    df["mention_count"]       = df["mention_count"].fillna(0)

    # Engagement rate formula
    df["engagement_rate"] = df["retweet_count"] / (df["followers"] + 1)

    keep = ["followers", "verified", "retweet_count", "mention_count",
            "account_age_days", "username_randomness", "tweet_length",
            "hashtag_count", "engagement_rate", "fake"]

    return df[[c for c in keep if c in df.columns]]