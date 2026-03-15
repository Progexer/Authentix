import os, pandas as pd, numpy as np, joblib
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

ROOT=os.path.dirname(os.path.abspath(__file__))
DATASETS=os.path.join(ROOT,"datasets")
MODELS=os.path.join(ROOT,"models")
os.makedirs(MODELS,exist_ok=True)


def prepare_instagram():
    df=pd.read_csv(os.path.join(DATASETS,"instagram_dataset.csv"))
    print(f"\n[Instagram] Loaded {len(df)} rows")
    df=df.fillna(0)

    df["follower_ratio"]   = df["followers"] / (df["following"] + 1)
    df["posts_per_follow"] = df["posts"]     / (df["following"] + 1)

    # ── Absolute threshold labeling ──────────────────────────────────────
    # Real signals: high followers, high ratio, active posts
    # Fake signals: low followers + high following, no posts, no pic
    def label_ig(row):
        score = 0.0
        fr = row["follower_ratio"]

        # Real signals
        if row["followers"] >= 1_000_000: score -= 0.60
        elif row["followers"] >= 100_000: score -= 0.45
        elif row["followers"] >= 10_000:  score -= 0.30
        elif row["followers"] >= 1_000:   score -= 0.15
        if fr >= 100:   score -= 0.40
        elif fr >= 10:  score -= 0.25
        elif fr >= 2:   score -= 0.10
        if row["posts"] >= 100: score -= 0.10
        elif row["posts"] >= 30: score -= 0.05
        if row.get("profile_pic", 1) == 1:     score -= 0.10
        if row.get("joined_recently", 0) == 0: score -= 0.05
        if row.get("private", 0) == 1:         score -= 0.05

        # Fake signals
        if row["followers"] < 50 and row["following"] > 500:    score += 0.70
        elif row["followers"] < 200 and row["following"] > 1000: score += 0.55
        elif row["followers"] < 500 and row["following"] > 2000: score += 0.40
        if fr < 0.05:   score += 0.50
        elif fr < 0.1:  score += 0.35
        elif fr < 0.3:  score += 0.20
        if row["posts"] == 0:   score += 0.30
        elif row["posts"] < 5:  score += 0.20
        if row.get("profile_pic", 1) == 0:     score += 0.20
        if row.get("joined_recently", 0) == 1: score += 0.25

        return 1 if score > 0.15 else 0

    df["fake"] = df.apply(label_ig, axis=1)
    features=["followers","following","posts","profile_pic","joined_recently","private","follower_ratio","posts_per_follow"]
    print(f"  Fake:{df['fake'].sum()} ({df['fake'].mean():.0%}) Real:{(df['fake']==0).sum()}")
    return df, features


def prepare_facebook():
    df=pd.read_csv(os.path.join(DATASETS,"facebook.csv"))
    print(f"\n[Facebook] Loaded {len(df)} rows")
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col]=df[col].fillna(df[col].median())
    df=df.fillna(0)

    df["profile_completeness"] = (
        df["has_profile_pic"].clip(0,1)*0.35 +
        (df["bio_length"].clip(0,150)/150)*0.30 +
        df["verified"].clip(0,1)*0.20 +
        (1-df["suspicious_links_in_bio"].clip(0,1))*0.15
    )

    # ── Absolute threshold labeling ──────────────────────────────────────
    def label_fb(row):
        score = 0.0
        pc = row["profile_completeness"]

        # Real signals
        if row["verified"] == 1:                    score -= 0.60
        if row["followers"] >= 10_000:              score -= 0.30
        elif row["followers"] >= 1_000:             score -= 0.15
        if row["account_age_days"] >= 1825:         score -= 0.20
        elif row["account_age_days"] >= 730:        score -= 0.15
        elif row["account_age_days"] >= 365:        score -= 0.10
        if pc >= 0.75:                              score -= 0.15
        elif pc >= 0.50:                            score -= 0.08
        if row["bio_length"] >= 100:                score -= 0.08

        # Fake signals
        if row["suspicious_links_in_bio"] >= 1:    score += 0.55
        if row["username_randomness"] >= 0.7:      score += 0.40
        elif row["username_randomness"] >= 0.5:    score += 0.25
        if row["has_profile_pic"] == 0:            score += 0.25
        if row["bio_length"] < 5:                  score += 0.15
        if row["account_age_days"] < 30:           score += 0.40
        elif row["account_age_days"] < 90:          score += 0.25
        elif row["account_age_days"] < 180:         score += 0.10
        if row["posts"] == 0 and row["account_age_days"] > 90: score += 0.20

        return 1 if score > 0.15 else 0

    df["fake"] = df.apply(label_fb, axis=1)
    features=["has_profile_pic","bio_length","followers","following","follower_following_ratio",
              "account_age_days","posts","posts_per_day","verified","suspicious_links_in_bio",
              "username_randomness","username_length","profile_completeness"]
    print(f"  Fake:{df['fake'].sum()} ({df['fake'].mean():.0%}) Real:{(df['fake']==0).sum()}")
    return df, features


def prepare_twitter():
    df=pd.read_csv(os.path.join(DATASETS,"twitter.csv"))
    print(f"\n[Twitter] Loaded {len(df)} rows")
    df=df.rename(columns={"Username":"username","Follower Count":"followers","Verified":"verified",
                           "Retweet Count":"retweet_count","Mention Count":"mention_count",
                           "Created At":"created_at","Tweet":"tweet_text","Hashtags":"hashtags"})

    def usr_rand(u):
        if not isinstance(u,str) or len(u)<2: return 0.5
        u=u.lower(); dr=sum(c.isdigit() for c in u)/len(u)
        al=sum(c.isalpha() for c in u)
        vr=sum(c in "aeiou" for c in u if c.isalpha())/max(1,al)
        return round(min(1.0,dr*0.5+(1-vr)*0.3+(u.count("_")/len(u))*0.2),4)

    def parse_age(d):
        try: return max(1,(datetime.now()-pd.to_datetime(d).to_pydatetime().replace(tzinfo=None)).days)
        except: return 365

    def cnt_ht(h): return 0 if pd.isna(h) or str(h).strip()=="" else len(str(h).strip().split())

    df["username_randomness"]=df["username"].apply(usr_rand)
    df["account_age_days"]=df["created_at"].apply(parse_age)
    df["hashtag_count"]=df["hashtags"].apply(cnt_ht)
    df["tweet_length"]=df["tweet_text"].fillna("").apply(len)
    df["verified"]=df["verified"].map({True:1,False:0}).fillna(0)
    df["followers"]=df["followers"].fillna(0)
    df["retweet_count"]=df["retweet_count"].fillna(0)
    df["mention_count"]=df["mention_count"].fillna(0)
    df["engagement_rate"]=df["retweet_count"]/(df["followers"]+1)

    # ── Absolute threshold labeling ──────────────────────────────────────
    def label_tw(row):
        score = 0.0

        # Real signals
        if row["verified"] == 1:                    score -= 0.65
        if row["followers"] >= 1_000_000:           score -= 0.50
        elif row["followers"] >= 100_000:           score -= 0.40
        elif row["followers"] >= 10_000:            score -= 0.25
        elif row["followers"] >= 1_000:             score -= 0.10
        if row["retweet_count"] >= 50:              score -= 0.20
        elif row["retweet_count"] >= 10:            score -= 0.10
        if row["account_age_days"] >= 1825:         score -= 0.15
        elif row["account_age_days"] >= 730:        score -= 0.10
        elif row["account_age_days"] >= 365:        score -= 0.05

        # Fake signals
        if row["followers"] < 20:                   score += 0.60
        elif row["followers"] < 100:                score += 0.40
        elif row["followers"] < 500:                score += 0.15
        if row["mention_count"] >= 5:               score += 0.45
        elif row["mention_count"] >= 4:             score += 0.30
        if row["hashtag_count"] >= 6:               score += 0.35
        elif row["hashtag_count"] >= 4:             score += 0.20
        if row["username_randomness"] >= 0.7:       score += 0.40
        elif row["username_randomness"] >= 0.5:     score += 0.25
        if row["account_age_days"] < 30:            score += 0.35
        elif row["account_age_days"] < 90:           score += 0.20
        elif row["account_age_days"] < 180:          score += 0.10

        return 1 if score > 0.15 else 0

    df["fake"] = df.apply(label_tw, axis=1)
    features=["followers","verified","retweet_count","mention_count","account_age_days",
              "username_randomness","tweet_length","hashtag_count","engagement_rate"]
    print(f"  Fake:{df['fake'].sum()} ({df['fake'].mean():.1%}) Real:{(df['fake']==0).sum()}")
    return df, features


def train_and_save(platform, df, features, model_name):
    X=df[[f for f in features if f in df.columns]].fillna(0)
    y=df["fake"].astype(int)
    used=list(X.columns)
    scaler=MinMaxScaler(); X_sc=scaler.fit_transform(X)
    counts=y.value_counts(); strat=y if len(counts)>1 and counts.min()>=2 else None
    X_tr,X_te,y_tr,y_te=train_test_split(X_sc,y,test_size=0.2,random_state=42,stratify=strat)
    model=RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=-1)
    model.fit(X_tr,y_tr); yp=model.predict(X_te)
    acc=accuracy_score(y_te,yp); prec=precision_score(y_te,yp,zero_division=0)
    rec=recall_score(y_te,yp,zero_division=0); f1=f1_score(y_te,yp,zero_division=0)
    print(f"\n{'='*50}\n  {platform.upper()} RESULTS\n{'='*50}")
    print(f"  Accuracy:{acc:.2%} Precision:{prec:.2%} Recall:{rec:.2%} F1:{f1:.2%}")
    print(f"  Confusion Matrix:\n{confusion_matrix(y_te,yp)}")
    print(classification_report(y_te,yp,target_names=["Real","Fake"],zero_division=0))
    print("  Feature Importances:")
    for ft,im in sorted(zip(used,model.feature_importances_),key=lambda x:-x[1]):
        print(f"    {ft:<28} {im:.4f}  {'█'*int(im*40)}")
    sp=os.path.join(MODELS,model_name)
    joblib.dump({"model":model,"scaler":scaler,"features":used,"accuracy":round(acc,4),
                 "precision":round(prec,4),"recall":round(rec,4),"f1":round(f1,4)},sp)
    print(f"\n  Saved → {sp}")
    return acc,f1


if __name__=="__main__":
    print("\n"+"="*50+"\n  TRAINING ALL MODELS\n"+"="*50)
    results={}
    for name,fn,mfile in [("Instagram",prepare_instagram,"instagram_model.pkl"),
                           ("Facebook",prepare_facebook,"facebook_model.pkl"),
                           ("Twitter",prepare_twitter,"twitter_model.pkl")]:
        try:
            df,feat=fn(); acc,f1=train_and_save(name.lower(),df,feat,mfile); results[name]=(acc,f1)
        except Exception as e: print(f"[ERROR] {name}: {e}")
    print("\n"+"="*50+"\n  SUMMARY\n"+"="*50)
    for p,(a,f) in results.items(): print(f"  {p:<12} Accuracy:{a:.2%}  F1:{f:.2%}")
    print("\n  Models saved in /models/\n  Run: python web_app/app.py\n")