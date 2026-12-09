from datasets import load_dataset
from sklearn.model_selection import train_test_split
from pathlib import Path

#1. Load BANKING77 and map integer label IDs (0..76) to readable intent names
ds_dict = load_dataset("PolyAI/banking77") 
label_names = ds_dict["train"].features["label"].names  # list of 77 intent names (index 0..76)


train_df = ds_dict["train"].to_pandas()
test_df = ds_dict["test"].to_pandas()


train_df["intent"]=train_df["label"].map(lambda x:label_names[x])
test_df["intent"]=test_df["label"].map(lambda x:label_names[x])

#2. Remove normalized train-test leaks from train only (keeps official test benchmark untouched)
test_norm=set(test_df["text"].str.strip().str.lower())

before_count = len(train_df)
is_leaked = train_df["text"].str.strip().str.lower().isin(test_norm)
train_df = train_df[~is_leaked].reset_index(drop=True)

print("Number of rows dropped from train:", before_count - len(train_df))
print("Remaining train rows:", len(train_df))

#3. Stratified 80/20 train/val split to preserve class ratios across imbalanced intents
train_split,val_split=train_test_split(
    train_df,test_size=0.2,random_state=42,
    stratify=train_df["label"])

#4. Ensure data/ exists on fresh clones (ignored in .gitignore) and export splits
data_dir=Path("data")
data_dir.mkdir(parents = True,exist_ok = True)

train_split.to_csv(data_dir / "train.csv",index = False)
val_split.to_csv(data_dir / "val.csv",index = False)
test_df.to_csv(data_dir / "test.csv",index = False)

print(f"Saved splits -> train: {len(train_split)}, val: {len(val_split)}, test: {len(test_df)}")
print(f"Unique intents -> train: {train_split['intent'].nunique()}, val: {val_split['intent'].nunique()}, test: {test_df['intent'].nunique()}")