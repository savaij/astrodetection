import pandas as pd
import numpy as np
from collections import Counter
from datetime import date, timedelta
import re
import warnings
import networkx as nx
from networkx.algorithms import community
from ipysigma import Sigma
from typing import Iterable, Optional, Dict, Tuple, TypeVar, Union

from sklearn.metrics.pairwise import cosine_similarity, linear_kernel
from sklearn.feature_extraction.text import TfidfTransformer
from scipy.sparse import csr_matrix
from pandas.api.types import CategoricalDtype


_Result = TypeVar("_Result")
_InspectionResult = Union[_Result, Tuple[_Result, dict]]


def _json_value(value):
    """Convert a detail value or identifier to a JSON-compatible value."""
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if pd.isna(value):
        return None
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (timedelta, np.timedelta64)):
        return pd.Timedelta(value).isoformat()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else str(value)
    if isinstance(value, (str, int)):
        return value
    return str(value)


def _percentage_details(rows, numerator, denominator):
    details = {"rows": rows, "numerator": int(numerator), "denominator": int(denominator)}
    if denominator == 0:
        details["reason"] = "No eligible rows or accounts in the denominator."
    return details


def _account_ids(df, username_col):
    return df[username_col] if username_col in df.columns else df.index.to_series()


def _account_rows(df, username_col, **values):
    fields = ("account", *values)
    return [
        {field: _json_value(value) for field, value in zip(fields, row)}
        for row in zip(_account_ids(df, username_col), *values.values())
    ]


def _creation_week_rows(unit_ids, weeks, week_counts):
    members = unit_ids.groupby(weeks, sort=False).agg(list)
    return [
        {
            "week_start": week.start_time.date().isoformat(),
            "count": int(count),
            "members": _json_value(members[week]),
        }
        for week, count in week_counts.items()
    ]


def _activity_rows(counts):
    return [
        {"account": _json_value(account), "activity_count": int(count)}
        for account, count in counts.items() if count > 0
    ]


def copypasta_score(matches, df, threshold=1, *, inspection=False):
    """
    Calculates the percentage of rows in `df` that appear in `matches` 
    at least `threshold` times.

    Parameters:
        matches (pd.DataFrame): Must contain 'source' and 'target' columns.
        df (pd.DataFrame): Original DataFrame to evaluate.
        threshold (int): Minimum number of occurrences to consider a match.

    Returns:
        Percentage of rows with at least `threshold` matches.
    """
    all_matches = list(matches['source']) + list(matches['target'])
    match_counts = Counter(all_matches)
    counts_series = df.index.to_series().map(match_counts).fillna(0)
    mask = counts_series >= threshold
    count = len(df[mask])
    if not inspection:
        return count / len(df) * 100

    score = count / len(df) * 100 if len(df) else None
    rows = [
        {"post_id": _json_value(post_id), "match_count": int(matches_count)}
        for post_id, matches_count in counts_series[mask].items()
    ]
    return score, _percentage_details(rows, count, len(df))


def copypasta_score_hub(
    G: nx.Graph,
    df: pd.DataFrame,
    threshold: Optional[float] = None,
    weight_col: str = "weight",
    dup_types: Optional[Union[str, Iterable[str]]] = None,
    *,
    inspection: bool = False,
) -> _InspectionResult[float]:
    """Calculate the percentage of posts in the largest similarity component.

    ``G`` is the post-level network returned by ``create_network(...,
    return_sigma=False)``. Duplicate relationships are treated as undirected,
    regardless of the concrete NetworkX graph type supplied by the caller.

    Args:
        G: Post-level NetworkX graph. Node identifiers must correspond to the
            index of ``df``.
        df: Original post DataFrame. Every row contributes to the denominator,
            including posts that do not occur in ``G``.
        threshold: Optional minimum edge weight. When ``None`` (default), all
            eligible edges are retained.
        weight_col: Edge attribute containing the similarity score. Defaults to
            ``"weight"``, the attribute created by ``create_network``.
        dup_types: Optional duplicate type or iterable of duplicate types to
            retain. When ``None`` (default), all edge types are retained.

    Returns:
        Percentage of rows in ``df`` whose post IDs belong to the largest
        connected component. Returns 0 for an empty DataFrame or when no
        eligible edge remains.
    """

    if not isinstance(G, nx.Graph):
        raise TypeError(
            "G must be a NetworkX graph; call create_network with "
            "return_sigma=False"
        )

    if df.empty:
        if inspection:
            return 0.0, {**_percentage_details([], 0, len(df)), "component_sizes": []}
        return 0.0

    if not df.index.is_unique:
        raise ValueError("df must be indexed by unique post IDs")

    df_node_ids = [str(node_id) for node_id in df.index]
    if len(set(df_node_ids)) != len(df_node_ids):
        raise ValueError("df post IDs must remain unique when converted to strings")
    valid_nodes = set(df_node_ids)

    if isinstance(dup_types, str):
        allowed_types = {dup_types}
    elif dup_types is None:
        allowed_types = None
    else:
        allowed_types = set(dup_types)

    # semantic_faiss emits unordered pairs. create_network stores them in a
    # DiGraph for visualization, but direction has no meaning for components.
    filtered_graph = nx.Graph()
    post_ids = {} if inspection else None
    for source, target, edge_data in G.edges(data=True):
        source_id, target_id = source, target
        source = str(source)
        target = str(target)

        # Only posts in the original DataFrame can contribute to the numerator.
        if source not in valid_nodes or target not in valid_nodes or source == target:
            continue

        if allowed_types is not None and edge_data.get("dup_type") not in allowed_types:
            continue

        if threshold is not None:
            edge_weight = edge_data.get(weight_col)
            if edge_weight is None or pd.isna(edge_weight):
                continue
            try:
                if edge_weight < threshold:
                    continue
            except TypeError as exc:
                raise TypeError(
                    f"Edge attribute {weight_col!r} must contain numeric values"
                ) from exc

        filtered_graph.add_edge(source, target, **edge_data)
        if inspection:
            post_ids.setdefault(source, source_id)
            post_ids.setdefault(target, target_id)

    components = nx.connected_components(filtered_graph)
    if not inspection:
        largest_component = max(components, key=len, default=())
        return len(largest_component) / len(df) * 100

    components = list(components)
    largest_component = max(components, key=len, default=())
    rows = [{"post_id": _json_value(post_ids[post_id])} for post_id in sorted(largest_component)]
    count = len(largest_component)
    details = _percentage_details(rows, count, len(df))
    details["component_sizes"] = sorted((len(c) for c in components), reverse=True)
    return count / len(df) * 100, details


def get_top_users(df, percent=1, username_col: str = 'username', *, inspection=False):
    """Calculate the percentage of posts coming from the top *percent* most active users.

    Parameters:
        df (pd.DataFrame)
        percent (float|int): Percentage of users to consider (e.g. 1 => top 1%).
        username_col (str): Column name containing the user handle. Defaults to 'username'.

    Returns:
        (posts_percent, top_users_count)
    """
    user_post_counts = df[username_col].value_counts()

    ratio = percent / 100

    # Calculate x% of the total number of users (rounded up)
    top_x_percent_count = int(np.ceil(len(user_post_counts) * ratio))

    # Extract the top users
    top_users = user_post_counts.head(top_x_percent_count)

    # Filter the original dataframe to include only these users
    top_users_df = df[df[username_col].isin(top_users.index)]

    if not inspection:
        return len(top_users_df) / len(df) * 100, top_x_percent_count

    score = len(top_users_df) / len(df) * 100 if len(df) else None
    details = _percentage_details(_activity_rows(top_users), len(top_users_df), len(df))
    return (score, top_x_percent_count), details


def _evenness(counts) -> Optional[float]:
    """
    Pielou's evenness index (H / H_max) expressed as a percentage.

    Parameters:
        counts: Iterable of non-negative category counts.

    Returns:
        float | None: 0 => all mass concentrated in one category, 100 => perfectly
        uniform distribution. None when fewer than 2 non-empty categories are
        present (H_max == 0, index undefined).
    """
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts > 0]

    if len(counts) < 2:
        return None

    p = counts / counts.sum()
    h = -np.sum(p * np.log2(p))

    return h / np.log2(len(counts)) * 100


def account_activity_evenness(
    df: pd.DataFrame, username_col: str = 'username', *, inspection: bool = False,
) -> _InspectionResult[Optional[float]]:
    """
    Calculate how evenly posts are spread across accounts.

    A low value means activity is concentrated in a few very active accounts,
    which is a typical signature of coordinated campaigns.

    Parameters:
        df (pd.DataFrame): The input DataFrame with a username column.
        username_col (str): Column name containing the user handle. Defaults to 'username'.

    Returns:
        float | None: Evenness index (0-100), or None with fewer than 2 accounts.
    """
    user_post_counts = df[username_col].value_counts()
    score = _evenness(user_post_counts.values)
    if not inspection:
        return score

    details = {"rows": _activity_rows(user_post_counts)}
    if score is None:
        details["reason"] = "Fewer than two accounts with activity."
    return score, details


def calculate_zero_fw_score(
    df: pd.DataFrame,
    followers_col: str = 'followers',
    following_col: str = 'following',
    username_col: str = 'username',
    deduplicate_accounts: bool = False,
    *,
    inspection: bool = False,
) -> _InspectionResult[float]:
    """
    Calculate the percentage of rows where both 'followers' and 'following' are less than 1.
    
    Parameters:
        df (pd.DataFrame): The input DataFrame, which must have 'followers', 'following',
                           and a 'name' attribute (either a value or a pd.Series).
    
    Returns:
        tuple: zero_score_percent where zero_score_percent is rounded to 4 decimal places.
    """
    if deduplicate_accounts and username_col in df.columns:
        df = df.drop_duplicates(subset=[username_col]).copy()

    mask = (df[followers_col] < 1) & (df[following_col] < 1)
    selected = df[mask]
    zero_score = len(selected) / len(df) * 100 if len(df) > 0 else 0
    if not inspection:
        return zero_score

    rows = _account_rows(selected, username_col, followers=selected[followers_col], following=selected[following_col])
    return zero_score, _percentage_details(rows, len(selected), len(df))

def calculate_low_fw_score(
    df: pd.DataFrame,
    followers_col: str = 'followers',
    following_col: str = 'following',
    username_col: str = 'username',
    n_followers: int = 10,
    n_following: int = 10,
    deduplicate_accounts: bool = False,
    *,
    inspection: bool = False,
) -> _InspectionResult[float]:
    """
    Calculate the percentage of rows where both 'followers' and 'following' are less than specified thresholds.
    
    Parameters:
        df (pd.DataFrame): The input DataFrame, which must have 'followers', 'following',
                           and a 'name' attribute (either a value or a pd.Series).

    Returns:
        tuple: (name, low_fw_score_percent) where low_fw_score_percent is rounded to 4 decimal places.
    """

    if deduplicate_accounts and username_col in df.columns:
        df = df.drop_duplicates(subset=[username_col]).copy()

    mask = (df[followers_col] < n_followers) & (df[following_col] < n_following)
    selected = df[mask]
    low_fw_score = len(selected) / len(df) * 100 if len(df) > 0 else 0
    if not inspection:
        return low_fw_score

    rows = _account_rows(selected, username_col, followers=selected[followers_col], following=selected[following_col])
    return low_fw_score, _percentage_details(rows, len(selected), len(df))

def following_followers_ratio_score(
    df: pd.DataFrame,
    followers_col: str = 'followers',
    following_col: str = 'following',
    username_col: str = 'username',
    ratio_threshold: float = 10,
    deduplicate_accounts: bool = False,
    *,
    inspection: bool = False,
) -> _InspectionResult[float]:
    """
    Calculate the percentage of rows where following / followers exceeds `ratio_threshold`.

    Accounts that follow far more users than follow them back are a common signature
    of newly created or automated profiles.

    Parameters:
        df (pd.DataFrame): The input DataFrame, which must have 'followers' and 'following' columns.
        ratio_threshold (float): Minimum following/followers ratio. Default is 10.

    Returns:
        float: Percentage (0-100) of rows above the ratio threshold.
    """
    if len(df) == 0:
        if inspection:
            return 0, _percentage_details([], 0, 0)
        return 0

    if deduplicate_accounts and username_col in df.columns:
        df = df.drop_duplicates(subset=[username_col]).copy()

    # followers == 0 with following > 0 yields inf (counted as suspicious);
    # 0 / 0 yields NaN, which never satisfies the comparison but stays in the denominator.
    ratio = df[following_col] / df[followers_col]
    mask = ratio > ratio_threshold

    count = mask.sum()
    score = count / len(df) * 100
    if not inspection:
        return score

    selected = df[mask]
    rows = _account_rows(
        selected, username_col, followers=selected[followers_col],
        following=selected[following_col], ratio=ratio[mask],
    )
    return score, _percentage_details(rows, count, len(df))

def no_image_description_score(
    df: pd.DataFrame,
    bio_col: str = 'bio',
    avatar_col: str = 'avatar',
    username_col: str = 'username',
    deduplicate_accounts: bool = False,
    *,
    inspection: bool = False,
) -> _InspectionResult[float]:
    """
    Calculate the percentage of users with no bio and a default/empty/missing avatar.
    
    Parameters:
        df (pd.DataFrame): The input DataFrame, which must have 'bio', 'avatar'
                           
    
    Returns:
        tuple: (name, no_image_description_percent) where the percent is rounded to 4 decimal places.
    """

    if deduplicate_accounts and username_col in df.columns:
        df = df.drop_duplicates(subset=[username_col]).copy()

    mask_desc = (df[bio_col] == "") | (df[bio_col].isna())

    mask_image = (
        (df[avatar_col] == 'https://abs.twimg.com/sticky/default_profile_images/default_profile_normal.png') |
        (df[avatar_col] == '') |
        (df[avatar_col].isna())
    )

    mask = mask_desc & mask_image
    selected = df[mask]
    zero_score = len(selected) / len(df) * 100 if len(df) > 0 else 0
    if not inspection:
        return zero_score

    rows = _account_rows(
        selected, username_col,
        bio_status=("missing" if missing else "empty" for missing in selected[bio_col].isna()),
        avatar_status=(
            "missing" if pd.isna(avatar) else "empty" if avatar == "" else "default"
            for avatar in selected[avatar_col]
        ),
    )
    return zero_score, _percentage_details(rows, len(selected), len(df))

def over_tot_post_per_day(
    df: pd.DataFrame,
    threshold: int = 70,
    tweets_per_day_col: str = 'tweets_per_day',
    username_col: str = 'username',
    deduplicate_accounts: bool = False,
    *,
    inspection: bool = False,
) -> _InspectionResult[float]:
    """
    Calculate the percentage of users that post more than a specified number of posts per day.

    Parameters:
        df (pd.DataFrame): The input DataFrame, which must have 'tweet_per_day' column
        threshold (int): The minimum number of posts per day to consider. Default is 70
    """
    if deduplicate_accounts and username_col in df.columns:
        df = df.drop_duplicates(subset=[username_col]).copy()

    mask = df[tweets_per_day_col] > threshold
    score = mask.value_counts(normalize=True).get(True, 0) * 100
    if not inspection:
        return score

    selected = df[mask]
    rows = _account_rows(selected, username_col, posts_per_day=selected[tweets_per_day_col])
    return score, _percentage_details(rows, len(selected), mask.count())


def _match_username_digits(username: str, num_digits: int):
    pattern = r'\d{' + str(num_digits) + r'}$'
    return re.search(pattern, username)

def default_handle_score(
    df: pd.DataFrame,
    num_digits: int = 5,
    username_col: str = 'username',
    deduplicate_accounts: bool = False,
    *,
    inspection: bool = False,
) -> _InspectionResult[float]:
    """
    Calculate the percentage of usernames that end with a given number of digits.
    
    Parameters:
        df (pd.DataFrame): The input DataFrame with a 'username' column and a 'name' attribute.
        num_digits (int): The number of trailing digits to check in usernames (default is 5).
    
    Returns:
        tuple: (name, default_handle_percent) rounded to 2 decimal places.
    """
    if deduplicate_accounts and username_col in df.columns:
        df = df.drop_duplicates(subset=[username_col]).copy()

    matches = df[username_col].apply(lambda x: bool(_match_username_digits(x, num_digits)))
    if matches.any():
        n_true = matches.value_counts(normalize=True).get(True, 0) * 100
    else:
        n_true = 0.0

    if not inspection:
        return n_true

    selected = df.loc[matches.eq(True), username_col]
    rows = [
        {"handle": _json_value(handle), "suffix": _match_username_digits(handle, num_digits).group()}
        for handle in selected
    ]
    return n_true, _percentage_details(rows, len(selected), matches.count())

def check_recent_account(
    df: pd.DataFrame, 
    account_creation_col: str = 'createdDate',
    tweet_date_col: str = 'tweet_date',
    age_days_threshold: int = 30,
    username_col: str = 'username',
    deduplicate_accounts: bool = False,
    *,
    inspection: bool = False,
):
    """
    Calculate the percentage of accounts created within a certain number of days before the tweet date.
    """
    df = df.copy()
    df[tweet_date_col] = pd.to_datetime(df[tweet_date_col]).dt.tz_localize(None)
    df[account_creation_col] = pd.to_datetime(df[account_creation_col]).dt.tz_localize(None)

    if deduplicate_accounts and username_col in df.columns:
        # Keep the oldest post for each account, so the account is evaluated at
        # its minimum observed age (delta_days).
        df = df.sort_values(tweet_date_col, kind='stable').drop_duplicates(
            subset=[username_col],
            keep='first',
        )

    delta_days = (df[tweet_date_col] - df[account_creation_col]).dt.days

    recent_accounts = delta_days < age_days_threshold

    selected = df[recent_accounts]
    proportion = len(selected) / len(df) * 100 if len(df) > 0 else 0
    if not inspection:
        return proportion

    rows = _account_rows(
        selected, username_col, created_at=selected[account_creation_col],
        activity_at=selected[tweet_date_col], age_days=delta_days[recent_accounts],
    )
    return proportion, _percentage_details(rows, len(selected), len(df))

def check_creation_week_cluster(
    df: pd.DataFrame, 
    account_creation_col: str = 'createdDate', 
    n_weeks: int = 4,
    username_col: str = 'username',
    deduplicate_accounts: bool = False,
    *,
    inspection: bool = False,
) -> _InspectionResult[float]:
    """
    Calculate the percentage of accounts created within the top N most common account creation weeks.
    """
    if deduplicate_accounts and username_col in df.columns:
        df = df.drop_duplicates(subset=[username_col]).copy()

    creation_weeks = df[account_creation_col].dt.to_period('W')
    week_counts = creation_weeks.value_counts()

    if not len(df):
        if inspection:
            return 0, _percentage_details([], 0, 0)
        return 0

    top_weeks = week_counts[:n_weeks]
    count = top_weeks.sum()
    score = count / len(df) * 100
    if not inspection:
        return score

    unit_ids = _account_ids(df, username_col) if deduplicate_accounts else df.index.to_series()
    rows = _creation_week_rows(unit_ids, creation_weeks, week_counts)
    for row, week in zip(rows, week_counts.index):
        row["included"] = week in top_weeks.index
    return score, _percentage_details(rows, count, len(df))

def creation_week_evenness(
    df: pd.DataFrame,
    account_creation_col: str = 'createdDate',
    username_col: str = 'username',
    deduplicate_accounts: bool = False,
    *,
    inspection: bool = False,
) -> _InspectionResult[Optional[float]]:
    """
    Calculate how evenly account creations are spread across weeks.

    A low value means most accounts were created in a burst of a few weeks,
    which suggests a batch-created network.

    Returns:
        float | None: Evenness index (0-100), or None with fewer than 2 creation weeks.
    """
    if deduplicate_accounts and username_col in df.columns:
        df = df.drop_duplicates(subset=[username_col]).copy()

    creation_weeks = pd.to_datetime(df[account_creation_col]).dt.to_period('W')
    week_counts = creation_weeks.value_counts()

    score = _evenness(week_counts.values)
    if not inspection:
        return score

    unit_ids = _account_ids(df, username_col) if deduplicate_accounts else df.index.to_series()
    details = {"rows": _creation_week_rows(unit_ids, creation_weeks, week_counts)}
    if score is None:
        details["reason"] = "Fewer than two creation weeks with valid dates."
    return score, details

def avg_activity_per_account(
    df: pd.DataFrame,
    username_col: str = 'username',
    type_col: str = 'row_type',
    *,
    inspection: bool = False,
) -> _InspectionResult[dict]:
    """
    Calculate the average number of posts, retweets and total rows per unique account.

    All three averages share the same denominator (total unique accounts in `df`),
    so they remain comparable and additive.

    Returns:
        dict: 'avg_posts_per_account', 'avg_retweets_per_account' (both None when
        `type_col` is absent) and 'avg_activity_per_account'.
    """
    accounts = df[username_col]
    n_users = accounts.nunique()
    has_types = type_col in df.columns
    if has_types and (n_users or inspection):
        posts = df[type_col] == 'post'
        retweets = df[type_col] == 'retweet'

    result = {
        'avg_posts_per_account': posts.sum() / n_users if n_users and has_types else None,
        'avg_retweets_per_account': retweets.sum() / n_users if n_users and has_types else None,
        'avg_activity_per_account': len(df) / n_users if n_users else None,
    }
    if not inspection:
        return result

    counts = accounts.value_counts()
    counts = counts[counts > 0]
    rows = _activity_rows(counts)
    if has_types:
        post_counts = accounts[posts].value_counts()
        retweet_counts = accounts[retweets].value_counts()
        for account, row in zip(counts.index, rows):
            row["post_count"] = int(post_counts.get(account, 0))
            row["retweet_count"] = int(retweet_counts.get(account, 0))

    # Rows without an account contribute to the activity totals used in the averages.
    missing = accounts.isna()
    if missing.any():
        row = {"account": None, "activity_count": int(missing.sum())}
        if has_types:
            row.update(post_count=int(posts[missing].sum()), retweet_count=int(retweets[missing].sum()))
        rows.append(row)

    details = {"rows": rows, "denominator": int(n_users)}
    if not n_users:
        details["reason"] = "No rows with an identified account."
    elif not has_types:
        details["reason"] = "Activity type is unavailable for the post and retweet averages."
    return result, details


def _mentioned_handles(tweet):
    # Find all @mentions in the tweet using Twitter's username rules
    # Pattern matches @ followed by 1-15 alphanumeric characters or underscores
    # (?<!\w) ensures @ is not preceded by a word character
    return re.findall(r'(?<!\w)@([a-z0-9_]{1,15})', tweet.lower())

def excessive_tags_score(
    df: pd.DataFrame, 
    tweet_text_col: str = 'tweet',
    *,
    inspection: bool = False,
):
    """
    Calculate the excessive tags score for a DataFrame of tweets.
    
    Args:
        df (pd.DataFrame): DataFrame containing tweets.
        tweet_text_col (str): Name of the column with tweet texts.
        
    Returns:
        float: Proportion of tweets with excessive tags.
    """
    df = df.dropna(subset=[tweet_text_col])
    excessive_tagged = df[tweet_text_col].apply(lambda tweet: len(_mentioned_handles(tweet)) > 4)
    count = excessive_tagged.sum()
    score = count / len(df) * 100
    if not inspection:
        return score

    rows = []
    for row_id, tweet in df.loc[excessive_tagged.eq(True), tweet_text_col].items():
        handles = _mentioned_handles(tweet)
        rows.append({"row_id": _json_value(row_id), "mention_count": len(handles), "handles": handles})
    return score, _percentage_details(rows, count, len(df))


WORD_RE = re.compile(r"\b\w+(?:['’]\w+)*\b", flags=re.UNICODE)
SENTENCE_SPLIT_RE = re.compile(r"[.!?…]+(?:[\"'»”’)\]]+)?\s*")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)


def _median_sentence_length(text: str) -> float:
    """Median number of words per sentence in `text` (NaN if it has no words).

    URLs are removed first, since their dots would otherwise split sentences.
    """
    lengths = [len(WORD_RE.findall(s)) for s in SENTENCE_SPLIT_RE.split(_URL_RE.sub(" ", text))]
    lengths = [n for n in lengths if n > 0]
    return np.median(lengths) if lengths else np.nan


def cv_sentence_length(
    df: pd.DataFrame,
    tweet_text_col: str = 'tweet',
    *,
    inspection: bool = False,
) -> _InspectionResult[Optional[float]]:
    """
    Coefficient of variation (std / mean) of the per-text median sentence length.

    Each text is reduced to the median number of words per sentence; the CV is then
    computed across texts. A low value means texts share a very uniform sentence
    structure, which can signal templated or generated content.

    Args:
        df (pd.DataFrame): DataFrame containing texts.
        tweet_text_col (str): Name of the column with texts.

    Returns:
        float | None: Coefficient of variation (population std), or None with fewer
        than 2 texts containing words.
    """
    medians = df[tweet_text_col].dropna().map(_median_sentence_length).dropna()

    score = medians.std(ddof=0) / medians.mean() if len(medians) >= 2 else None
    if not inspection:
        return score

    rows = [
        {"row_id": _json_value(row_id), "median_sentence_length": _json_value(median)}
        for row_id, median in medians.items()
    ]
    details = {"rows": rows}
    if score is None:
        details["reason"] = "Fewer than two texts containing words."
    return score, details


def temporal_peak_entropy(
    df: pd.DataFrame,
    tweet_date_col: str = 'tweet_date',
    bin_minutes: float = 10,
    window_bins: Optional[int] = 6,
    *,
    inspection: bool = False,
) -> _InspectionResult[Optional[float]]:
    """
    Pielou evenness of the activity inside the busiest window of consecutive time bins.

    Every row (post or retweet) is one activity. Timestamps are floored to `bin_minutes`
    bins (empty bins included); the window of `window_bins` consecutive bins with the
    highest total activity is selected (earliest one on ties) and its distribution is
    scored as J = -sum(p_i * ln p_i) / ln(K), with K = `window_bins`. Empty bins add
    nothing to the sum but still count in K. When the observed span is shorter than K
    bins, the window is padded with empty bins, so K is always fixed.

    With `window_bins=None` the window is the whole observed span (oldest to most recent
    bin, empty bins included), so J becomes the Pielou evenness of the full distribution
    and K is the number of bins in that span.

    A value near 0 means the peak is concentrated in very few bins (a burst, typical of
    coordinated activity); near 1 means activity is spread uniformly over the window.

    Args:
        df (pd.DataFrame): DataFrame of activities (posts and retweets).
        tweet_date_col (str): Column with activity timestamps. Parsed as in
            `create_coActivity_graph` (UTC-normalized, unparseable/missing values dropped).
        bin_minutes (float): Width of each time bin in minutes. Default is 10.
        window_bins (int | None): Number of consecutive bins in the window (K). Default
            is 6. None => the whole span from the oldest to the most recent bin.

    Returns:
        float | None: Evenness in [0, 1], or None when `df` has no valid timestamp, or
        when `window_bins=None` and all activity falls in a single bin (K = 1, undefined).
    """
    if bin_minutes <= 0:
        raise ValueError("bin_minutes must be positive")
    if window_bins is not None:
        if int(window_bins) != window_bins or window_bins < 2:
            raise ValueError("window_bins must be None or an integer >= 2 (ln(1) = 0 leaves J undefined)")
        window_bins = int(window_bins)

    if df.empty or tweet_date_col not in df.columns:
        if inspection:
            return None, {"rows": [], "reason": "No activity timestamps available."}
        return None

    ts = pd.to_datetime(df[tweet_date_col], utc=True, errors='coerce').dropna()
    if ts.empty:
        if inspection:
            return None, {"rows": [], "reason": "No valid activity timestamps."}
        return None

    bin_width = pd.Timedelta(minutes=bin_minutes)
    binned = ts.dt.floor(bin_width)
    full_range = pd.date_range(binned.min(), binned.max(), freq=bin_width)
    counts = binned.value_counts().reindex(full_range, fill_value=0).to_numpy(dtype=float)

    if window_bins is None:
        # Whole-span evenness: K = number of bins between the oldest and newest activity.
        window_bins = len(counts)

    if len(counts) < window_bins:
        counts = np.pad(counts, (0, window_bins - len(counts)))

    # Rolling sums via cumulative sum; argmax returns the first (earliest) maximum.
    cumsum = np.concatenate(([0.0], np.cumsum(counts)))
    window_sums = cumsum[window_bins:] - cumsum[:-window_bins]
    start = int(np.argmax(window_sums))
    window = counts[start:start + window_bins]

    score = None
    if window_bins >= 2:
        p = window[window > 0] / window.sum()
        h = -np.sum(p * np.log(p))
        score = float(np.clip(h / np.log(window_bins), 0.0, 1.0))
    if not inspection:
        return score

    window_start = full_range[start]
    details = {
        "window_start": window_start.isoformat(),
        "window_end": (window_start + window_bins * bin_width).isoformat(),
        "rows": [
            {"bin_start": (window_start + offset * bin_width).isoformat(), "count": int(count)}
            for offset, count in enumerate(window)
        ],
    }
    if score is None:
        details["reason"] = "Only one time bin in the observed span."
    return score, details


#find communities in G_sharing and save them as node attributes for later use in Gephi

def get_similarity_hub_score(
    G_sharing, df, threshold=0.9, username_col="screen name", type_col="row_type",
    return_communities=False, *, inspection=False,
):
    """
    Compute the similarity hub score based on the largest community in the co-sharing graph.

    The score represents the proportion of retweeting users that belong to the largest
    connected community after filtering edges below a similarity threshold. A higher score
    indicates a more concentrated coordinated-activity hub.

    Args:
        G_sharing (nx.Graph): Co-sharing similarity graph returned by coSharing().
            Edges must have a 'weight' attribute representing cosine similarity.
        df (pd.DataFrame): DataFrame containing retweet event rows. Used to count the total number of unique retweeting users.
        threshold (float): Minimum edge weight to retain. Edges with weight < threshold
            are removed before community detection. Default is 0.9.
        username_col (str): Name of the column in df that holds user identifiers.
            Default is "screen name".
        type_col (str or None): Name of the column in df that identifies row type.
            If provided, only rows where type_col == 'retweet' are counted as users.
            If None, all rows are counted. Default is "row_type".
        return_communities (bool): If True, also return the account names (node ids) of
            the largest community. Default is False.

    Returns:
        float: The hub score as a percentage (0–100). Calculated as:
            (size of largest community / total unique retweeting users) * 100.
            Returns 0 if there are no retweeting users.
        list: Only when `return_communities` is True, returned alongside the score as a
            tuple `(score, largest_community_accounts)`. Account names (node ids) belonging
            to the largest community, or an empty list when no community was found.
    """

    G_sharing = G_sharing.copy()  # avoid modifying the original graph

    # Graphs built with create_co*_graph(..., fast_graph=True) carry the weight_threshold
    # used at construction time. Edges below it were never generated, so filtering here at
    # a lower threshold would silently under-connect the graph and skew the score.
    built_with = G_sharing.graph.get('weight_threshold')
    if built_with is not None and threshold < built_with:
        warnings.warn(
            f"This graph was built in fast mode with weight_threshold={built_with}: edges with "
            f"weight in [{threshold}, {built_with}) do not exist. Use threshold >= {built_with} "
            f"for a correct result.",
            stacklevel=2,
        )

    edges_to_remove = [(u, v) for u, v, d in G_sharing.edges(data=True) if d.get('weight', 0) < threshold]

    G_sharing.remove_edges_from(edges_to_remove)
    G_sharing.remove_nodes_from(list(nx.isolates(G_sharing)))

    communities = community.greedy_modularity_communities(G_sharing, weight='weight')

    largest_community = communities[0] if communities else set()
    largest_community_size = len(largest_community)

    if type_col:
        n_users = df[df[type_col]=='retweet'][username_col].nunique()
    else:
        n_users = df[username_col].nunique()

    score = largest_community_size / n_users if n_users > 0 else 0
    score = score * 100

    if not (return_communities or inspection):
        return score

    members = list(largest_community)
    result = (score, members) if return_communities else score
    if not inspection:
        return result

    rows = [{"account": _json_value(account)} for account in members]
    details = _percentage_details(rows, largest_community_size, n_users)
    details["threshold"] = _json_value(threshold)
    return result, details

def get_concentration_score(
    G_sharing: nx.Graph,
    df: pd.DataFrame,
    threshold: float = 0.9,
    username_col: str = "screen name",
    type_col: Optional[str] = "row_type",
    *,
    inspection: bool = False,
) -> _InspectionResult[Optional[float]]:
    """Return concentration 1-J of the reference population, on a 0-1 scale.

    Edges with weight < threshold (missing weight defaults to 0) and isolated
    nodes are removed from a copy of the graph. Connected components of sizes
    s_i are used, rather than the modularity communities of the hub score.
    N is the number of unique, non-null users in df: retweet rows when type_col
    is provided, otherwise all rows. Users outside the filtered graph count as
    singleton components, giving 1-J = sum(s_i * ln(s_i)) / (N * ln(N)).

    A score of 1 means all users form one component; 0 means all users are isolated.
    Returns None when N <= 1. Raises ValueError if a retained graph node is
    absent from the reference population. The input graph is never modified.
    """
    graph = G_sharing.copy()
    built_with = graph.graph.get('weight_threshold')
    if built_with is not None and threshold < built_with:
        warnings.warn(
            f"This graph was built in fast mode with weight_threshold={built_with}: edges with "
            f"weight in [{threshold}, {built_with}) do not exist. Use threshold >= {built_with} "
            f"for a correct result.",
            stacklevel=2,
        )
    graph.remove_edges_from([
        (u, v) for u, v, data in graph.edges(data=True)
        if data.get('weight', 0) < threshold
    ])
    graph.remove_nodes_from(list(nx.isolates(graph)))

    rows = df[df[type_col] == 'retweet'] if type_col else df
    users = set(rows[username_col].dropna())
    if not set(graph.nodes).issubset(users):
        raise ValueError('Filtered graph nodes are absent from the reference population')
    n_users = len(users)
    if n_users <= 1 and not inspection:
        return None

    if n_users <= 1:
        # With at most one reference account, only a retained self-loop can form a component.
        components = [set(graph)] if graph else []
    else:
        components = nx.connected_components(graph)
    if inspection:
        component_rows = [
            {"size": len(component), "members": _json_value(list(component))}
            for component in components
        ]
        sizes = np.asarray([row["size"] for row in component_rows], dtype=float)
    else:
        sizes = np.asarray([len(component) for component in components], dtype=float)

    score = None
    if n_users > 1:
        score = float(np.clip(
            np.sum(sizes * np.log(sizes)) / (n_users * np.log(n_users)), 0, 1
        ))
    if not inspection:
        return score

    details = {"rows": component_rows, "isolated_count": n_users - graph.number_of_nodes()}
    if score is None:
        details["reason"] = "Fewer than two accounts in the reference population."
    return score, details


def compute_bot_likelihood_metrics(
    df: pd.DataFrame,
    matches: pd.DataFrame = None,
    matches_threshold: int = 1,
    num_digits: int = 5,
    top_x_percent: int = 1,
    over_post_per_day_threshold: int = 70,
    age_days_threshold: int = 30,
    n_weeks: int = 4,
    G_sharing: nx.Graph = None,
    similarity_sharing_threshold: float = 0.9,
    G_temporal: nx.Graph = None,
    temporal_threshold: float = 0.9,
    G_url: nx.Graph = None,
    url_threshold: float = 0.9,
    n_followers: int = 10,
    n_following: int = 10,
    fw_ratio_threshold: float = 10,
    # Column name overrides (keep defaults for backwards compatibility)
    username_col: str = 'username',
    followers_col: str = 'followers',
    following_col: str = 'following',
    bio_col: str = 'bio',
    avatar_col: str = 'avatar',
    tweets_per_day_col: str = 'tweets_per_day',
    account_creation_col: str = 'createdDate',
    tweet_date_col: str = 'tweet_date',
    tweet_text_col: str = 'tweet',
    type_col: str = 'row_type',
    G_copypasta: nx.Graph = None,
    copypasta_hub_threshold: Optional[float] = None,
    copypasta_hub_dup_types: Optional[Union[str, Iterable[str]]] = None,
    deduplicate_accounts: bool = False,
    return_communities: bool = False,
    peak_entropy_bin_minutes: float = 10,
    peak_entropy_window_bins: Optional[int] = 6,
) -> dict:
    """
    Combine multiple behavioral metrics to estimate the likelihood that a set of accounts consists of bots
    or is engaged in coordinated inauthentic behavior.

    Computes behavioral and network indicators. Each metric is included in the result dict only when the required
    columns are present in `df` (or the required arguments are provided); otherwise its value is None.

    Parameters:
        df (pd.DataFrame): Main DataFrame containing account/post data.
        matches (pd.DataFrame, optional): DataFrame with 'source' and 'target' columns (output of
            `semantic_faiss`). When provided, the copypasta score is computed.
        matches_threshold (int): Minimum number of match occurrences to count a post as duplicated
            for the copypasta score. Default is 1.
        G_copypasta (nx.Graph, optional): Post-level similarity graph returned by
            `create_network(..., return_sigma=False)`. Required to compute the
            copypasta hub score.
        copypasta_hub_threshold (float, optional): Minimum edge similarity used for
            the copypasta hub score. When None, all graph edges are retained.
        copypasta_hub_dup_types (str or iterable, optional): Duplicate type or types
            retained for the copypasta hub score. When None, all types are retained.
        deduplicate_accounts (bool): If True, account-quality indicators are calculated
            once per unique account. Defaults to False to preserve the historical behavior.
        return_communities (bool): If True, forwarded to every `get_similarity_hub_score`
            call (similarity, temporal and URL hub scores). Adds the account names of each
            largest community to the result dict. Defaults to False.
        num_digits (int): Number of trailing digits in a username that qualifies it as a
            "default handle" (e.g. auto-generated). Default is 5.
        top_x_percent (int): Percentage of most-active users to consider for the top-user dominance
            metric (e.g. 1 => top 1%). Default is 1.
        over_post_per_day_threshold (int): Minimum tweets-per-day value above which a user is
            considered an over-poster. Default is 70.
        age_days_threshold (int): Maximum account age in days (at time of tweet) to classify an
            account as recently created. Default is 30.
        n_weeks (int): Number of top account-creation weeks used to compute the creation-week
            cluster metric. Default is 4.
        G_sharing (nx.Graph, optional): Co-sharing similarity graph (output of
            `create_coSharing_graph`). Required to compute the similarity hub score.
        similarity_sharing_threshold (float): Minimum edge weight to retain when filtering
            `G_sharing` before community detection. Default is 0.9.
        G_temporal (nx.Graph, optional): Co-activity temporal similarity graph (output of
            `create_coActivity_graph`). Required to compute the temporal hub score.
        temporal_threshold (float): Minimum edge weight to retain when filtering `G_temporal`
            before community detection. Default is 0.9.
        G_url (nx.Graph, optional): Co-URL similarity graph (output of `create_coURL_graph`).
            Required to compute the URL hub score.
        url_threshold (float): Minimum edge weight to retain when filtering `G_url` before
            community detection. Default is 0.9.
        fw_ratio_threshold (float): Minimum following/followers ratio above which a row is
            considered suspicious. Default is 10.
        peak_entropy_bin_minutes (float): Time-bin width in minutes for the temporal peak
            entropy. Default is 10.
        peak_entropy_window_bins (int): Number of consecutive bins in the temporal peak
            entropy window. Default is 6 (one hour with 10-minute bins). None => the window
            is the whole span (oldest to most recent bin): evenness of the full distribution.
        username_col (str): Column name for user handles. Default is 'username'.
        followers_col (str): Column name for follower count. Default is 'followers'.
        following_col (str): Column name for following count. Default is 'following'.
        bio_col (str): Column name for user biography/description. Default is 'bio'.
        avatar_col (str): Column name for avatar URL. Default is 'avatar'.
        tweets_per_day_col (str): Column name for average tweets per day. Default is 'tweets_per_day'.
        account_creation_col (str): Column name for account creation date. Default is 'createdDate'.
        tweet_date_col (str): Column name for tweet/post date. Default is 'tweet_date'.
        tweet_text_col (str): Column name for tweet text. Default is 'tweet'.
        type_col (str): Column name identifying the row type (e.g. 'retweet'). Used by the
            similarity hub score to filter retweeting users. Default is 'row_type'.

    Returns:
        dict: Dictionary with the following keys (value is None when data is unavailable):
            - 'copypasta_score (%)': % of posts appearing in at least `matches_threshold` duplicate pairs.
            - 'copypasta_hub_score (%)': % of all posts in `df` belonging to the
              largest connected component of `G_copypasta`.
            - 'top_users_post_percent (%)': % of posts authored by the top `top_x_percent`% of users.
            - 'top_users_count': Absolute number of users in the top-percent group.
            - 'zero_followers_and_following (%)': % of rows where both followers and following < 1.
            - 'high_following_followers_ratio (%)': % of rows where following / followers >
              `fw_ratio_threshold` (rows with 0 followers and >0 following count as suspicious).
            - 'no_image_and_description (%)': % of rows with an empty bio and a default/missing avatar.
            - 'default_handle_score (%)': % of usernames ending with `num_digits` or more digits.
            - 'over_tweet_per_day (%)': % of rows where tweets_per_day exceeds `over_post_per_day_threshold`.
            - 'recent_account_creation (%)': % of rows where account age at tweet time < `age_days_threshold` days.
            - 'top_creation_weeks (%)': % of accounts created in the top `n_weeks` most common creation weeks.
            - 'excessive_tags_score (%)': % of tweets mentioning more than 4 users (@tags).
            - 'similarity_hub_score (%)': % of retweeting users belonging to the largest community in `G_sharing`.
            - 'temporal_hub_score (%)': % of users belonging to the largest community in `G_temporal` (shared activity time bins).
            - 'url_hub_score (%)': % of users belonging to the largest community in `G_url` (shared URLs).
            - 'similarity_concentration': Concentration 1-J (0-1) of retweeting users in `G_sharing`.
            - 'temporal_concentration': Concentration 1-J (0-1) of all users in `G_temporal`.
            - 'url_concentration': Concentration 1-J (0-1) of all users in `G_url`.
              Concentration is 1 for one component containing all users, 0 for all users
              isolated, and None for fewer than 2 users or unavailable input data.
            - 'similarity_hub_largest_community': Account names in the largest `G_sharing` community.
              Only present when `return_communities=True`.
            - 'temporal_hub_largest_community': Account names in the largest `G_temporal` community.
              Only present when `return_communities=True`.
            - 'url_hub_largest_community': Account names in the largest `G_url` community.
              Only present when `return_communities=True`.
            - 'number_of_original_tweets': Absolute count of rows where `type_col` == 'post', or None if `type_col` is absent.
            - 'number_of_retweets': Absolute count of rows where `type_col` == 'retweet', or None if `type_col` is absent.
            - 'number_of_tweets_or_retweets_with_text': Absolute count of rows with non-null `tweet_text_col`, or None if absent.
            - 'account_activity_evenness (%)': Pielou evenness of the per-account post distribution.
            - 'creation_week_evenness (%)': Pielou evenness of the account-creation-week distribution.
            - 'avg_posts_per_account': Mean number of `type_col` == 'post' rows per unique account.
            - 'avg_retweets_per_account': Mean number of `type_col` == 'retweet' rows per unique account.
            - 'avg_activity_per_account': Mean number of rows (posts + retweets) per unique account.
            - 'cv_sentence_length': Coefficient of variation (std / mean) across `type_col` == 'post'
              texts of each text's median sentence length in words. Low => uniform sentence
              structure. None with fewer than 2 texts containing words.
            - 'temporal_peak_entropy': Pielou evenness (0-1, not %) of all rows' activity across
              the `peak_entropy_window_bins` bins of the busiest window. Low => burst concentrated
              in few bins. None when `tweet_date_col` is absent or has no valid timestamp. With
              `peak_entropy_window_bins=None` it is computed over the whole span (None if that
              span is a single bin).

        Note on polarity: the two evenness indices are *inverted* —
        0 means maximum concentration (all activity in one account / all accounts created in one
        week, i.e. highly suspicious) and 100 means a perfectly uniform distribution. They are None
        when there are fewer than 2 accounts / creation weeks, where the index is undefined.
        'temporal_peak_entropy' has the same inverted polarity, on a 0-1 scale.
        The three concentration indices are on a 0-1 scale: higher means more concentrated.
    """

    results = {}

    # 1. Copypasta Score (solo se fornito `matches`)
    if matches is not None:
        results['copypasta_score (%)'] = copypasta_score(matches, df, matches_threshold)

    # 1.1 Copypasta Hub Score (largest post-similarity component / all original posts)
    if G_copypasta is not None:
        results['copypasta_hub_score (%)'] = copypasta_score_hub(
            G_copypasta,
            df,
            threshold=copypasta_hub_threshold,
            dup_types=copypasta_hub_dup_types,
        )
    else:
        results['copypasta_hub_score (%)'] = None

    # 2. Top User Dominance
    top_users_percent, top_users_n = get_top_users(df, top_x_percent, username_col=username_col)
    results['top_users_post_percent (%)'] = top_users_percent
    results['top_users_count'] = top_users_n

    # 3. Zero Followers & Following
    if followers_col in df.columns and following_col in df.columns:
        results['zero_followers_and_following (%)'] = calculate_zero_fw_score(df, followers_col=followers_col, following_col=following_col, username_col=username_col, deduplicate_accounts=deduplicate_accounts)
    else:
        results['zero_followers_and_following (%)'] = None

    #3.1 Low Followers & Following
    if followers_col in df.columns and following_col in df.columns:
        results['low_followers_and_following (%)'] = calculate_low_fw_score(df, followers_col=followers_col, following_col=following_col, username_col=username_col, n_followers=n_followers, n_following=n_following, deduplicate_accounts=deduplicate_accounts)
    else:
        results['low_followers_and_following (%)'] = None

    #3.2 High Following/Followers Ratio
    if followers_col in df.columns and following_col in df.columns:
        results['high_following_followers_ratio (%)'] = following_followers_ratio_score(df, followers_col=followers_col, following_col=following_col, username_col=username_col, ratio_threshold=fw_ratio_threshold, deduplicate_accounts=deduplicate_accounts)
    else:
        results['high_following_followers_ratio (%)'] = None

    # 4. No Image and Description
    if bio_col in df.columns and avatar_col in df.columns:
        results['no_image_and_description (%)'] = no_image_description_score(df, bio_col=bio_col, avatar_col=avatar_col, username_col=username_col, deduplicate_accounts=deduplicate_accounts)
    else:
        results['no_image_and_description (%)'] = None

    # 5. Default Handle Score
    if username_col in df.columns:
        results['default_handle_score (%)'] = default_handle_score(df, num_digits, username_col=username_col, deduplicate_accounts=deduplicate_accounts)
    else:
        results['default_handle_score (%)'] = None

    if tweets_per_day_col in df.columns:
        results['over_tweet_per_day (%)'] = over_tot_post_per_day(df, over_post_per_day_threshold, tweets_per_day_col=tweets_per_day_col, username_col=username_col, deduplicate_accounts=deduplicate_accounts)
    else:
        results['over_tweet_per_day (%)'] = None

    # 6. Recent Account Creation
    if account_creation_col in df.columns and tweet_date_col in df.columns:
        results['recent_account_creation (%)'] = check_recent_account(df, account_creation_col=account_creation_col, tweet_date_col=tweet_date_col, age_days_threshold=age_days_threshold, username_col=username_col, deduplicate_accounts=deduplicate_accounts)
    else:
        results['recent_account_creation (%)'] = None
    
    # 7. Account Creation weeks clusters
    if account_creation_col in df.columns:
        results['top_creation_weeks (%)'] = check_creation_week_cluster(df, account_creation_col=account_creation_col, n_weeks=n_weeks, username_col=username_col, deduplicate_accounts=deduplicate_accounts)
    else:
        results['top_creation_weeks (%)'] = None
    
    # 8. Excessive Tags Score
    if tweet_text_col in df.columns:
        results['excessive_tags_score_full_dataset (%)'] = excessive_tags_score(df, tweet_text_col=tweet_text_col)

        df_original_tweets = df[df[type_col] == 'post'] if type_col in df.columns else df

        if not df_original_tweets.empty:
            results['excessive_tags_score_original_tweets (%)'] = excessive_tags_score(df_original_tweets, tweet_text_col=tweet_text_col)
    else:
        results['excessive_tags_score_full_dataset (%)'] = None
    
    # 9. Similarity Hub Score
    if G_sharing is not None and username_col in df.columns:
        hub_result = get_similarity_hub_score(G_sharing, df, threshold=similarity_sharing_threshold, username_col=username_col, type_col=type_col, return_communities=return_communities)
        if return_communities:
            score, largest_community = hub_result
            results['similarity_hub_largest_community'] = largest_community
        else:
            score = hub_result
        results['similarity_hub_score (%)'] = score
        results['similarity_concentration'] = get_concentration_score(
            G_sharing, df, threshold=similarity_sharing_threshold,
            username_col=username_col, type_col=type_col,
        )
    else:
        results['similarity_hub_score (%)'] = None
        results['similarity_concentration'] = None
        if return_communities:
            results['similarity_hub_largest_community'] = None

    # 10. Temporal Hub Score (shared activity time bins; counts all users, no row-type filter)
    if G_temporal is not None and username_col in df.columns:
        hub_result = get_similarity_hub_score(G_temporal, df, threshold=temporal_threshold, username_col=username_col, type_col=None, return_communities=return_communities)
        if return_communities:
            score, largest_community = hub_result
            results['temporal_hub_largest_community'] = largest_community
        else:
            score = hub_result
        results['temporal_hub_score (%)'] = score
        results['temporal_concentration'] = get_concentration_score(
            G_temporal, df, threshold=temporal_threshold,
            username_col=username_col, type_col=None,
        )
    else:
        results['temporal_hub_score (%)'] = None
        results['temporal_concentration'] = None
        if return_communities:
            results['temporal_hub_largest_community'] = None

    # 11. URL Hub Score (shared links; counts all users, no row-type filter)
    if G_url is not None and username_col in df.columns:
        hub_result = get_similarity_hub_score(G_url, df, threshold=url_threshold, username_col=username_col, type_col=None, return_communities=return_communities)
        if return_communities:
            score, largest_community = hub_result
            results['url_hub_largest_community'] = largest_community
        else:
            score = hub_result
        results['url_hub_score (%)'] = score
        results['url_concentration'] = get_concentration_score(
            G_url, df, threshold=url_threshold,
            username_col=username_col, type_col=None,
        )
    else:
        results['url_hub_score (%)'] = None
        results['url_concentration'] = None
        if return_communities:
            results['url_hub_largest_community'] = None

    # 12. Account Activity Evenness (low => activity concentrated in few accounts)
    if username_col in df.columns:
        evenness = account_activity_evenness(df, username_col=username_col)
        results['account_activity_evenness (%)'] = evenness
    else:
        results['account_activity_evenness (%)'] = None

    # 13. Creation Week Evenness (low => accounts created in a burst)
    if account_creation_col in df.columns:
        evenness = creation_week_evenness(df, account_creation_col=account_creation_col, username_col=username_col, deduplicate_accounts=deduplicate_accounts)
        results['creation_week_evenness (%)'] = evenness
    else:
        results['creation_week_evenness (%)'] = None

    # 14. Average Activity per Account
    if username_col in df.columns:
        for key, value in avg_activity_per_account(df, username_col=username_col, type_col=type_col).items():
            results[key] = value
    else:
        for key in ('avg_posts_per_account', 'avg_retweets_per_account', 'avg_activity_per_account'):
            results[key] = None

    # 15. Sentence Length Variation (low => uniform sentence structure across original posts)
    if tweet_text_col in df.columns:
        df_original_tweets = df[df[type_col] == 'post'] if type_col in df.columns else df
        results['cv_sentence_length'] = cv_sentence_length(df_original_tweets, tweet_text_col=tweet_text_col)
    else:
        results['cv_sentence_length'] = None

    # 16. Temporal Peak Entropy (low => busiest window concentrated in few bins; all rows)
    if tweet_date_col in df.columns:
        results['temporal_peak_entropy'] = temporal_peak_entropy(
            df,
            tweet_date_col=tweet_date_col,
            bin_minutes=peak_entropy_bin_minutes,
            window_bins=peak_entropy_window_bins,
        )
    else:
        results['temporal_peak_entropy'] = None

    return results
