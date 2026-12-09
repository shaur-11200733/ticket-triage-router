import pandas as pd
from datasets import load_dataset


ds_dict = load_dataset("PolyAI/banking77") 
label_names = ds_dict["train"].features["label"].names  # list of 77 intent names (index 0..76)


train_df = ds_dict["train"].to_pandas()
test_df = ds_dict["test"].to_pandas()

#Adding corresponding intent to each label
train_df["intent"]=train_df["label"].map(lambda x:label_names[x])
test_df["intent"]=test_df["label"].map(lambda x:label_names[x])

#Checking for number of rows
print("Train rows: ",len(train_df)) 
print("Test rows: ",len(test_df))

#Printing the first 5 rows
print(train_df.head(5))

#Checking data hygiene
#1.Missing NaN values or blank-space/whitespace count 
print("NaN values in train: ",train_df.isna().sum())
print("Blank/whitespace count in train: ",train_df[(train_df["text"].str.strip()=="")]["text"].count())
print("NaN values in test: ",test_df.isna().sum())
print("Blank/whitespace count in test: ",test_df[(test_df["text"].str.strip()=="")]["text"].count())

#2.Exact duplicate texts inside train_df and test_df
print("Count of duplicate text in train: ",train_df["text"].duplicated().sum())
print("Count of duplicate text in test: ",test_df["text"].duplicated().sum())

#3. Check raw and normalized train-test overlap for leakage

train_raw = set(train_df["text"])
test_raw = set(test_df["text"])
exact_overlap = train_raw & test_raw


train_norm = set(train_df["text"].str.strip().str.lower())
test_norm = set(test_df["text"].str.strip().str.lower())
norm_overlap = train_norm & test_norm

print(f"Exact train-test overlap: {len(exact_overlap)}")
print(f"Normalized train-test overlap: {len(norm_overlap)}")

# Printing the leaked quereis
if norm_overlap:
    print("Sample overlapping texts:", list(norm_overlap))



# Printing 3 sample queries to see the overlapping of queries
print(train_df[train_df["intent"]=="card_arrival"]["text"].head(3).tolist())
print(train_df[train_df["intent"]=="card_delivery_estimate"]["text"].head(3).tolist()) 

# 5 most common and least common intents in train_df along with their counts
print(train_df["intent"].value_counts().head(5))
print(train_df["intent"].value_counts().tail(5))



