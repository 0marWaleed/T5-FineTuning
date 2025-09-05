# 📝 Fine-Tuning T5 with QLoRA for Summarization  

This repository shows how to adapt **T5-base** for **abstractive summarization** using **Quantized LoRA (QLoRA)**. Instead of full fine-tuning (which is GPU-heavy), this method reduces memory usage by combining **4-bit quantization** with **LoRA adapters**—allowing large models to be trained on a single consumer GPU.  

---

## 📖 Overview  

The experiment is carried out on the **CNN/DailyMail dataset**, a well-known benchmark for summarization. Articles are transformed into concise summaries by teaching the model to map long passages into short, meaningful texts.  

The pipeline consists of:  
- Loading **T5-base** in 4-bit precision.  
- Adding lightweight **LoRA adapters** for trainable parameters.  
- Preparing the dataset with the `"summarize:"` prefix convention.  
- Training with Hugging Face’s **SFTTrainer** for supervised fine-tuning.  

---

## 🔧 Setup  

### Requirements  
Make sure you have Python 3.9+ and install the following:  
```bash
pip install transformers accelerate datasets trl bitsandbytes git+https://github.com/huggingface/peft.git einops
