import pandas as pd


def load_data(save_path: str) -> pd.DataFrame:
    return pd.read_parquet(
        save_path,
        columns=["user_id", "parent_asin", "rating", "timestamp"],
        engine="pyarrow",
    )


def timestamp_conversion(df: pd.DataFrame) -> pd.DataFrame:
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df


def deduplication(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(by="timestamp", ascending=False)
    df = df.drop_duplicates(subset=["user_id", "parent_asin"])
    return df


def filter_users(df: pd.DataFrame, min_interactions: int) -> pd.DataFrame:
    user_counts = df["user_id"].value_counts()
    df = df[df["user_id"].isin(user_counts[user_counts >= min_interactions].index)]
    return df


def temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(["user_id", "timestamp"])
    ranks = df.groupby("user_id")["timestamp"].rank(method="first", ascending=True)
    counts = df.groupby("user_id")["timestamp"].transform("count")

    train_df = df[ranks <= counts - 2].reset_index(drop=True)
    val_df = df[ranks == counts - 1].reset_index(drop=True)
    test_df = df[ranks == counts].reset_index(drop=True)

    assert len(train_df) + len(val_df) + len(test_df) == len(df), "Split lost rows"

    return train_df, val_df, test_df


def main(save_path: str, output_path: str):
    print("Loading data...")
    df = load_data(save_path)
    print("Timestamp conversion...")
    df = timestamp_conversion(df)
    print("Deduplication...")
    df = deduplication(df)
    print("Filtering users...")
    df = filter_users(df, 5)
    print("Temporal split...")
    train_df, val_df, test_df = temporal_split(df)
    print("Saving data...")
    print(train_df.head())
    print(val_df.head())
    print(test_df.head())
    train_df.to_parquet(output_path + "_train.parquet", engine="pyarrow")
    val_df.to_parquet(output_path + "_val.parquet", engine="pyarrow")
    test_df.to_parquet(output_path + "_test.parquet", engine="pyarrow")
    print("Data saved successfully")


if __name__ == "__main__":
    main(
        save_path="amazon_reviews_books.parquet",
        output_path="preprocessed_data.parquet",
    )
