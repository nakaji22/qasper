from datasets import load_dataset

def count_questions(split):
    return sum(len(x["qas"]) for x in split)

def main():
    # 1) Load Qasper
    ds = load_dataset("qasper", trust_remote_code=True)

    # 2) Save under current directory
    save_dir = "./qasper_saved"
    ds.save_to_disk(save_dir)
    print(f"✅ Saved dataset to: {save_dir}")

    # 3) Print paper count & question count
    print("\n=== Qasper Stats ===")
    for split_name in ["train", "validation", "test"]:
        papers = len(ds[split_name])
        questions = count_questions(ds[split_name])
        print(f"{split_name:10s} | papers: {papers:4d} | questions: {questions:5d}")

if __name__ == "__main__":
    main()
