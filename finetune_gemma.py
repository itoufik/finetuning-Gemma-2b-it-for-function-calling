import os
import json
from enum import Enum
from functools import partial

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, PeftConfig, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)
from trl import SFTConfig, SFTTrainer

from dotenv import load_dotenv
load_dotenv()

# Access the token


def setup_environment(config):
    """Sets the random seed for reproducibility and the Hugging Face token."""
    set_seed(config["seed_value"])
    os.environ['HF_TOKEN'] = os.getenv("HF_TOKEN")
    print("Environment setup complete.")


def get_and_prepare_dataset(config, tokenizer):
    """Loads, preprocesses, and prepares the dataset for training."""
    
    def preprocess(sample, tokenizer):
        """Preprocesses a single sample of the dataset."""
        messages = sample["messages"]
        if messages[0]["role"] == "system":
            system_message = messages.pop(0)["content"]
            messages[0]["content"] = f"{system_message}Also, before making a call to a function take the time to plan the function to take. Make that thinking process between <think>{{your thoughts}}</think>\n\n{messages[0]['content']}"
        return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

    dataset_name = config["dataset_name"]
    print(f"Loading dataset: {dataset_name}")
    dataset = load_dataset(dataset_name)
    dataset = dataset.rename_column("conversations", "messages")
    
    dataset = dataset.map(
        partial(preprocess, tokenizer=tokenizer),
        remove_columns="messages"
    )
    
    dataset_split = dataset["train"].train_test_split(test_size=0.1)
    
    # Using a smaller subset for demonstration purposes
    train_dataset = dataset_split["train"].select(range(100))
    test_dataset = dataset_split["test"].select(range(10))
    
    print("Dataset prepared and split.")
    print(f"Training samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    
    print("\n--- Sample preprocessed text ---")
    print(train_dataset[8]["text"])
    print("--------------------------------\n")
    
    return train_dataset, test_dataset


def configure_model_and_tokenizer(config):
    """Loads and configures the model and tokenizer."""

    class ChatmlSpecialTokens(str, Enum):
        TOOLS = "<tools>"
        EOTOOLS = "</tools>"
        THINK = "<think>"
        EOTHINK = "</think>"
        TOOL_CALL = "<tool_call>"
        EOTOOL_CALL = "</tool_call>"
        TOOL_RESPONSE = "<tool_response>"
        EOTOOL_RESPONSE = "</tool_response>"
        PAD_TOKEN = "<pad>"
        EOS_TOKEN = "<eos>"

        @classmethod
        def list(cls):
            return [c.value for c in cls]

    model_name = config["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        pad_token=ChatmlSpecialTokens.PAD_TOKEN.value,
        additional_special_tokens=ChatmlSpecialTokens.list(),
    )
    tokenizer.chat_template = "{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{% for message in messages %}{{ '<start_of_turn>' + message['role'] + '\n' + message['content'] | trim + '<end_of_turn><eos>\n' }}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}"

    print("Tokenizer configured with special tokens and chat template.")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        attn_implementation='eager',
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    model.resize_token_embeddings(len(tokenizer))
    
    print("Model loaded and token embeddings resized.")
    
    return model, tokenizer


def get_lora_config(config):
    """Creates and returns the LoRA configuration."""
    peft_config = LoraConfig(
        r=config["lora_rank"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=["gate_proj", "q_proj", "lm_head", "o_proj", "k_proj", "embed_tokens", "down_proj", "up_proj", "v_proj"],
        task_type=TaskType.CAUSAL_LM
    )
    print("LoRA config created.")
    return peft_config


def train_and_save_model(model, train_dataset, test_dataset, tokenizer, peft_config, config):
    """Initializes and runs the trainer, then saves the model."""
    training_arguments = SFTConfig(
        output_dir=config["output_dir"],
        per_device_train_batch_size=config["train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        eval_strategy="epoch",
        logging_steps=config["logging_steps"],
        learning_rate=config["learning_rate"],
        max_grad_norm=config["max_grad_norm"],
        num_train_epochs=config["num_train_epochs"],
        warmup_ratio=config["warmup_ratio"],
        lr_scheduler_type=config["lr_scheduler_type"],
        report_to="tensorboard",
        bf16=True,
        push_to_hub=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        packing=True,
        dataset_text_field="text",
        save_strategy="no",
        max_seq_length=config["max_seq_length"],
    )

    trainer = SFTTrainer(
        model=model,
        args=training_arguments,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        peft_config=peft_config,
    )

    print("Starting model training...")
    trainer.train()
    print("Training complete.")
    
    print(f"Saving model to {config['output_dir']}")
    trainer.save_model()
    
    return trainer


def push_to_hub(trainer, tokenizer, config):
    """Pushes the trained model and tokenizer to the Hugging Face Hub."""
    repo_id = f"{config['username']}/{config['output_dir']}"
    print(f"Pushing model to Hub: {repo_id}")
    trainer.push_to_hub(repo_id)
    
    print(f"Pushing tokenizer to Hub: {repo_id}")
    tokenizer.push_to_hub(repo_id)
    print("Push to Hub complete.")


def test_finetuned_model(config):
    """Loads and tests the fine-tuned model from the Hub."""
    print("\n--- Testing Fine-Tuned Model ---")
    print("NOTE: This step requires significant GPU memory and may cause OutOfMemoryError.")
    
    peft_model_id = f"{config['username']}/{config['output_dir']}"
    
    try:
        peft_config = PeftConfig.from_pretrained(peft_model_id)
        
        model = AutoModelForCausalLM.from_pretrained(
            peft_config.base_model_name_or_path,
            device_map="auto",
            torch_dtype=torch.bfloat16
        )
        tokenizer = AutoTokenizer.from_pretrained(peft_model_id)
        
        model.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(model, peft_model_id)
        model.eval()
        
        print("Model loaded successfully for testing.")
        
        test_prompt = "What is the weather in Paris?" # A simple prompt to test generation
        
        messages = [{"role": "user", "content": test_prompt}]
        
        tokenized_chat = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(model.device)
        
        print("\nGenerating response...")
        outputs = model.generate(tokenized_chat, max_new_tokens=100)
        
        decoded_output = tokenizer.decode(outputs[0])
        print("\n--- Model Output ---")
        print(decoded_output)
        print("--------------------\n")

    except Exception as e:
        print(f"An error occurred during model testing: {e}")
        print("This might be due to an OutOfMemoryError. Please check your GPU resources.")


def main():
    """Main function to run the fine-tuning pipeline."""
    with open("config.json") as f:
        config = json.load(f)

    # --- Pipeline ---
    setup_environment(config)

    # We need a tokenizer just for the preprocessing step
    temp_tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    temp_tokenizer.chat_template = "{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{% for message in messages %}{{ '<start_of_turn>' + message['role'] + '\n' + message['content'] | trim + '<end_of_turn><eos>\n' }}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}"
    
    train_dataset, test_dataset = get_and_prepare_dataset(config, temp_tokenizer)
    
    model, tokenizer = configure_model_and_tokenizer(config)
    
    peft_config = get_lora_config(config)
    
    trainer = train_and_save_model(model, train_dataset, test_dataset, tokenizer, peft_config, config)
    
    if config.get("username") and config.get("hf_token"):
        push_to_hub(trainer, tokenizer, config)
        test_finetuned_model(config)
    else:
        print("\nSkipping push to Hub and testing because Hugging Face username or token not provided.")
        print("To run these steps, set your HF_USERNAME and HF_TOKEN.")


if __name__ == "__main__":
    main()