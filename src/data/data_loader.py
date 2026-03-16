from datasets import load_dataset


def load_data(save_path: str, dataset_name: str, name: str):
    dataset = load_dataset(
        dataset_name, name=name, split="full", trust_remote_code=True
    )

    df = dataset.to_pandas()

    print(df.head())

    df.to_parquet(save_path)


if __name__ == "__main__":
    load_data(
        save_path="src/data/amazon_reviews_books.parquet",
        dataset_name="McAuley-Lab/Amazon-Reviews-2023",
        name="raw_review_Books",
    )
    print("Data loaded successfully")
