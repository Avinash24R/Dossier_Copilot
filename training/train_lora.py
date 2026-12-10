"""QLoRA fine-tuning (needs a GPU; NOT run as part of this repo yet).
Usage: python training/train_lora.py data_dir out_dir [base_model]
"""
import sys


def main(data, out, base="Qwen/Qwen2.5-7B-Instruct"):
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    ds = load_dataset("json", data_files={"train": f"{data}/train.jsonl", "val": f"{data}/val.jsonl"})
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=quant, device_map="auto")
    trainer = SFTTrainer(
        model=model, processing_class=AutoTokenizer.from_pretrained(base),
        train_dataset=ds["train"], eval_dataset=ds["val"],
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                               target_modules="all-linear", task_type="CAUSAL_LM"),
        args=SFTConfig(output_dir=out, num_train_epochs=3, per_device_train_batch_size=2,
                       gradient_accumulation_steps=8, learning_rate=2e-4,
                       eval_strategy="epoch", save_strategy="epoch", logging_steps=20))
    trainer.train()
    trainer.save_model(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
