import numpy as np


# ─────────────────────────────────────────────
#  SHARED FORMULAS
# ─────────────────────────────────────────────

def follower_ratio(followers, following):
    """followers / (following + 1)"""
    return round(followers / (following + 1), 4)


def posts_per_follow(posts, following):
    """posts / (following + 1)"""
    return round(posts / (following + 1), 4)


def username_randomness(username):
    """
    digit_ratio*0.5 + (1-vowel_ratio)*0.3 + underscore_ratio*0.2
    0 = human-like, 1 = bot-like
    """
    if not isinstance(username, str) or len(username) < 2:
        return 0.5
    u = username.lower()
    digit_ratio      = sum(c.isdigit() for c in u) / len(u)
    alpha            = sum(c.isalpha() for c in u)
    vowel_ratio      = sum(c in "aeiou" for c in u if c.isalpha()) / max(1, alpha)
    underscore_ratio = u.count("_") / len(u)
    return round(min(1.0, digit_ratio*0.5 + (1-vowel_ratio)*0.3 + underscore_ratio*0.2), 4)


def profile_completeness(has_pic, bio_length, verified, suspicious_links):
    """
    has_pic*0.35 + (bio_length/150)*0.30 + verified*0.20 + (1-suspicious_links)*0.15
    """
    return round(
        float(has_pic)  * 0.35 +
        (min(float(bio_length), 150) / 150) * 0.30 +
        float(verified) * 0.20 +
        (1 - float(suspicious_links)) * 0.15,
        4
    )


# ─────────────────────────────────────────────
#  INSTAGRAM FORMULAS
#
#  Real account patterns:
#    - Influencer : high followers (10k+), low following, many posts
#    - Normal user: moderate followers, moderate following, some posts
#    - Private    : fewer followers ok, has profile pic
#
#  Fake account patterns:
#    - Bot        : very low followers, very high following, few posts
#    - Spam       : random username, no pic, joined recently
#    - Bought     : high following, low followers, zero posts
# ─────────────────────────────────────────────

def instagram_suspicion_score(followers, following, posts, profile_pic, joined_recently, private):
    """
    Uses absolute real-world thresholds.
    Returns 0.0 (definitely real) to 1.0 (definitely fake)
    """
    score = 0.0
    fr = followers / (following + 1)

    # ── REAL signals (reduce score) ──────────────────────────────────────
    # Large follower count = influencer or popular account = REAL
    if followers >= 1_000_000:   score -= 0.60   # mega influencer
    elif followers >= 100_000:   score -= 0.45   # macro influencer
    elif followers >= 10_000:    score -= 0.30   # micro influencer
    elif followers >= 1_000:     score -= 0.15   # normal popular user

    # High follower ratio = people follow you more than you follow = REAL
    if fr >= 100:    score -= 0.40   # celebrity/influencer ratio
    elif fr >= 10:   score -= 0.25   # popular user
    elif fr >= 2:    score -= 0.10   # normal user

    # Active posting = real person
    if posts >= 500:    score -= 0.15
    elif posts >= 100:  score -= 0.10
    elif posts >= 30:   score -= 0.05

    # Profile completeness
    if profile_pic == 1:     score -= 0.10
    if joined_recently == 0: score -= 0.05
    if private == 1:         score -= 0.05  # private = real person

    # ── FAKE signals (increase score) ───────────────────────────────────
    # Very low followers with high following = classic bot
    if followers < 50 and following > 500:   score += 0.70
    elif followers < 200 and following > 1000: score += 0.55
    elif followers < 500 and following > 2000: score += 0.40

    # Low follower ratio = follows many, has few followers = bot
    if fr < 0.05:    score += 0.50
    elif fr < 0.1:   score += 0.35
    elif fr < 0.3:   score += 0.20

    # No posts at all
    if posts == 0:           score += 0.30
    elif posts < 5:          score += 0.20

    # No profile pic
    if profile_pic == 0:     score += 0.20

    # Brand new account
    if joined_recently == 1: score += 0.25

    return round(min(1.0, max(0.0, score)), 4)


def engineer_instagram_features(profile):
    followers       = float(profile.get("followers",       0))
    following       = float(profile.get("following",       1))
    posts           = float(profile.get("posts",           0))
    profile_pic     = int(profile.get("profile_pic",       1))
    joined_recently = int(profile.get("joined_recently",   0))
    private         = int(profile.get("private",           0))
    username        = str(profile.get("username",          ""))

    fr  = follower_ratio(followers, following)
    ppf = posts_per_follow(posts, following)
    ur  = username_randomness(username)
    sus = instagram_suspicion_score(followers, following, posts, profile_pic, joined_recently, private)

    return {
        "followers":           followers,
        "following":           following,
        "posts":               posts,
        "profile_pic":         profile_pic,
        "joined_recently":     joined_recently,
        "private":             private,
        "follower_ratio":      fr,
        "posts_per_follow":    ppf,
        "username_randomness": ur,
        "suspicion_score":     sus,
    }


# ─────────────────────────────────────────────
#  FACEBOOK FORMULAS
#
#  Real account patterns:
#    - Complete profile (bio, pic, verified)
#    - No suspicious links
#    - Established account (older than 6 months)
#    - Regular posting activity
#
#  Fake account patterns:
#    - Random username (lots of numbers)
#    - Suspicious/spam links in bio
#    - Incomplete profile
#    - Very new account
#    - Low activity despite existing for a while
# ─────────────────────────────────────────────

def facebook_suspicion_score(has_pic, bio_length, verified, suspicious_links,
                              username_rand, account_age_days, posts, followers):
    """
    Uses absolute real-world thresholds.
    Returns 0.0 (definitely real) to 1.0 (definitely fake)
    """
    score = 0.0
    pc = profile_completeness(has_pic, bio_length, verified, suspicious_links)

    # ── REAL signals ──────────────────────────────────────────────────────
    if verified == 1:           score -= 0.60   # verified = strong real
    if followers >= 10_000:     score -= 0.30
    elif followers >= 1_000:    score -= 0.15
    if account_age_days >= 1825: score -= 0.20  # 5+ years old
    elif account_age_days >= 730: score -= 0.15  # 2+ years old
    elif account_age_days >= 365: score -= 0.10  # 1+ year old
    if pc >= 0.75:              score -= 0.15
    elif pc >= 0.50:            score -= 0.08
    if bio_length >= 100:       score -= 0.08
    if posts >= 200:            score -= 0.10
    elif posts >= 50:           score -= 0.05

    # ── FAKE signals ──────────────────────────────────────────────────────
    if suspicious_links >= 1:   score += 0.55   # strongest fake signal
    if username_rand >= 0.7:    score += 0.40
    elif username_rand >= 0.5:  score += 0.25
    if has_pic == 0:            score += 0.25
    if bio_length < 5:          score += 0.15
    if account_age_days < 30:   score += 0.40
    elif account_age_days < 90:  score += 0.25
    elif account_age_days < 180: score += 0.10
    if posts == 0 and account_age_days > 90: score += 0.20
    elif posts < 5 and account_age_days > 180: score += 0.15

    return round(min(1.0, max(0.0, score)), 4)


def engineer_facebook_features(profile):
    has_pic    = float(profile.get("has_profile_pic",         1))
    bio_len    = float(profile.get("bio_length",              0))
    followers  = float(profile.get("followers",               0))
    following  = float(profile.get("following",               1))
    age        = float(profile.get("account_age_days",      365))
    posts      = float(profile.get("posts",                   0))
    verified   = float(profile.get("verified",                0))
    susp_links = float(profile.get("suspicious_links_in_bio", 0))
    usr_rand   = float(profile.get("username_randomness",     0))
    username   = str(profile.get("username", ""))
    ppd        = posts / max(age, 1)
    ff_ratio   = followers / (following + 1)
    pc         = profile_completeness(has_pic, bio_len, verified, susp_links)
    sus        = facebook_suspicion_score(has_pic, bio_len, verified, susp_links,
                                          usr_rand, age, posts, followers)

    return {
        "has_profile_pic":          has_pic,
        "bio_length":               bio_len,
        "followers":                followers,
        "following":                following,
        "follower_following_ratio": round(ff_ratio, 4),
        "account_age_days":         age,
        "posts":                    posts,
        "posts_per_day":            round(ppd, 4),
        "verified":                 verified,
        "suspicious_links_in_bio":  susp_links,
        "username_randomness":      usr_rand,
        "username_length":          float(len(username)),
        "profile_completeness":     pc,
        "suspicion_score":          sus,
    }


# ─────────────────────────────────────────────
#  TWITTER FORMULAS
#
#  Real account patterns:
#    - Verified badge
#    - High follower count (journalists, celebs, brands)
#    - Normal follower count with engagement (retweets)
#    - Reasonable mention count (1-3)
#    - Established account age
#
#  Fake/Bot account patterns:
#    - Very low followers with no verification
#    - Extremely high mention count (spam)
#    - Excessive hashtags (hashtag spam)
#    - Random username
#    - Very new account
#    - Zero or near-zero retweets (no engagement)
# ─────────────────────────────────────────────

def twitter_suspicion_score(followers, verified, mention_count,
                             account_age_days, usr_rand, hashtag_count,
                             retweet_count, engagement_rate):
    """
    Uses absolute real-world thresholds.
    Returns 0.0 (definitely real) to 1.0 (definitely fake)
    """
    score = 0.0

    # ── REAL signals ──────────────────────────────────────────────────────
    if verified == 1:           score -= 0.65   # verified = very strong real
    if followers >= 1_000_000:  score -= 0.50   # celebrity
    elif followers >= 100_000:  score -= 0.40   # popular account
    elif followers >= 10_000:   score -= 0.25   # established account
    elif followers >= 1_000:    score -= 0.10   # normal user
    if retweet_count >= 50:     score -= 0.20   # viral content = real
    elif retweet_count >= 10:   score -= 0.10
    if account_age_days >= 1825: score -= 0.15  # 5+ years
    elif account_age_days >= 730: score -= 0.10  # 2+ years
    elif account_age_days >= 365: score -= 0.05  # 1+ year
    if engagement_rate >= 0.01: score -= 0.10   # good engagement

    # ── FAKE signals ──────────────────────────────────────────────────────
    if followers < 20:          score += 0.60   # almost no followers
    elif followers < 100:       score += 0.40
    elif followers < 500:       score += 0.15
    if mention_count >= 5:      score += 0.45   # spam mentions
    elif mention_count >= 4:    score += 0.30
    if hashtag_count >= 6:      score += 0.35   # hashtag spam
    elif hashtag_count >= 4:    score += 0.20
    if usr_rand >= 0.7:         score += 0.40
    elif usr_rand >= 0.5:       score += 0.25
    if account_age_days < 30:   score += 0.35
    elif account_age_days < 90:  score += 0.20
    elif account_age_days < 180: score += 0.10

    return round(min(1.0, max(0.0, score)), 4)


def engineer_twitter_features(profile):
    followers  = float(profile.get("followers",    profile.get("follower_count", 0)))
    verified   = float(profile.get("verified",     0))
    retweets   = float(profile.get("retweet_count", 0))
    mentions   = float(profile.get("mention_count", 0))
    age        = float(profile.get("account_age_days", 365))
    tweet      = str(profile.get("tweet",    profile.get("tweet_text", "")))
    hashtags   = str(profile.get("hashtags", ""))
    username   = str(profile.get("username", ""))
    ht_count   = float(profile.get("hashtag_count",
                 len(hashtags.strip().split()) if hashtags.strip() else 0))
    ur         = username_randomness(username)
    engagement = retweets / (followers + 1)
    sus        = twitter_suspicion_score(followers, verified, mentions,
                                         age, ur, ht_count, retweets, engagement)

    return {
        "followers":           followers,
        "verified":            verified,
        "retweet_count":       retweets,
        "mention_count":       mentions,
        "account_age_days":    age,
        "username_randomness": ur,
        "tweet_length":        float(len(tweet)),
        "hashtag_count":       ht_count,
        "engagement_rate":     round(engagement, 6),
        "suspicion_score":     sus,
    }


# ─────────────────────────────────────────────
#  CLASSIFICATION
# ─────────────────────────────────────────────

def classify_score(fake_pct):
    if fake_pct < 30:  return "Real"
    if fake_pct < 60:  return "Suspicious"
    return "Fake"


def generate_reasons(platform, features, fake_pct):
    reasons = []

    if platform == "instagram":
        fr  = features.get("follower_ratio",   0)
        fol = features.get("followers",        0)
        fng = features.get("following",        0)
        pos = features.get("posts",            0)
        pic = features.get("profile_pic",      1)
        rec = features.get("joined_recently",  0)
        ppf = features.get("posts_per_follow", 0)

        # Real signals
        if fol >= 1_000_000:  reasons.append("Mega influencer level followers (1M+) — very likely real")
        elif fol >= 100_000:  reasons.append("Large follower count (100K+) — typical influencer pattern")
        elif fol >= 10_000:   reasons.append("Significant follower count — established account")
        if fr >= 100:         reasons.append("Very high follower ratio — content creator or public figure")
        elif fr >= 10:        reasons.append("Good follower-to-following ratio — organic growth")
        if pos >= 100:        reasons.append("Active posting history — consistent real user")
        if pic == 1 and rec == 0: reasons.append("Complete profile with history — real account indicator")

        # Fake signals
        if fol < 50 and fng > 500:  reasons.append("Very few followers but follows many accounts — bot pattern")
        if fr < 0.1:                reasons.append("Extremely low follower ratio — likely automated account")
        elif fr < 0.3:              reasons.append("Low follower-to-following ratio — suspicious pattern")
        if pos == 0:                reasons.append("No posts at all — inactive or fake account")
        elif pos < 5:               reasons.append("Very few posts — possibly newly created fake account")
        if pic == 0:                reasons.append("No profile picture — incomplete account")
        if rec == 1:                reasons.append("Account joined very recently — new or fake account")

    elif platform == "facebook":
        ver  = features.get("verified",                0)
        sl   = features.get("suspicious_links_in_bio", 0)
        pc   = features.get("profile_completeness",    0)
        age  = features.get("account_age_days",      365)
        ur   = features.get("username_randomness",     0)
        pic  = features.get("has_profile_pic",         1)
        bio  = features.get("bio_length",              0)
        fol  = features.get("followers",               0)
        pos  = features.get("posts",                   0)

        # Real signals
        if ver == 1:       reasons.append("Verified account — confirmed authentic by Facebook")
        if fol >= 10_000:  reasons.append("Large follower base — established public figure or brand")
        if age >= 1825:    reasons.append("Account is 5+ years old — long established presence")
        elif age >= 365:   reasons.append("Account has been active for over a year")
        if pc >= 0.75:     reasons.append("Profile is well completed — real person indicator")
        if bio >= 100:     reasons.append("Detailed bio — typical of genuine profiles")

        # Fake signals
        if sl >= 1:        reasons.append("Suspicious or spam links detected in bio — strong fake signal")
        if ur >= 0.5:      reasons.append("Username appears randomly generated — bot pattern")
        if pic == 0:       reasons.append("No profile picture set")
        if bio < 5:        reasons.append("Profile bio is empty or very short")
        if age < 30:       reasons.append("Account created less than a month ago — very new")
        elif age < 180:    reasons.append("Account is less than 6 months old")
        if pos == 0 and age > 90: reasons.append("No posts despite existing for months — suspicious inactivity")

    elif platform == "twitter":
        ver  = features.get("verified",           0)
        fol  = features.get("followers",          0)
        men  = features.get("mention_count",      0)
        ht   = features.get("hashtag_count",      0)
        age  = features.get("account_age_days", 365)
        ur   = features.get("username_randomness", 0)
        ret  = features.get("retweet_count",      0)
        eng  = features.get("engagement_rate",    0)

        # Real signals
        if ver == 1:        reasons.append("Verified account — confirmed authentic by Twitter/X")
        if fol >= 1_000_000: reasons.append("Over 1 million followers — celebrity or major public figure")
        elif fol >= 100_000: reasons.append("100K+ followers — well known public account")
        elif fol >= 10_000:  reasons.append("Established follower base — credible account")
        if ret >= 50:       reasons.append("High retweet count — content gets real engagement")
        if age >= 1825:     reasons.append("Account is 5+ years old — long standing presence")
        elif age >= 365:    reasons.append("Account has been active over a year")

        # Fake signals
        if fol < 20:        reasons.append("Almost no followers — strong bot indicator")
        elif fol < 100:     reasons.append("Very low follower count — suspicious account")
        if men >= 5:        reasons.append("Extremely high mention count — likely spam behavior")
        elif men >= 4:      reasons.append("High mention count — possible spam activity")
        if ht >= 6:         reasons.append("Excessive hashtag usage — hashtag spam pattern")
        elif ht >= 4:       reasons.append("High hashtag count — possible spam behavior")
        if ur >= 0.5:       reasons.append("Username contains random characters or numbers — bot pattern")
        if age < 30:        reasons.append("Account created very recently — new or fake account")

    if not reasons:
        reasons.append("No strong indicators found" if fake_pct < 40
                        else "Multiple weak suspicious signals detected")
    return reasons