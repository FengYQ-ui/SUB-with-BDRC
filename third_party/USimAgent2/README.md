# Exploring Human-Like Thinking in Search Simulations with Large Language Models

## 📄 Overview

This repository contains the source code for our paper: 

**Exploring Human-Like Thinking in Search Simulations with Large Language Models**   

_Erhan Zhang, Xingzhu Wang, Peiyuan Gong, Zixuan Yang, Jiaxin Mao_ 

Presented at **SIGIR 2025**

\> 📌 *Simulating user search behavior is a critical task in information retrieval, which can be employed for user behavior modeling, data augmentation, and system evaluation. Recent advancements in large language models (LLMs) have opened up new possibilities for generating human-like actions including  querying, browsing, and clicking. In this work, we explore the integration of human-like thinking into search simulations by leveraging LLMs to simulate users' hidden cognitive processes. Specifically, given a search task and context, we prompt LLMs to first think like a human before executing the corresponding action. As existing search datasets do not include users' thought processes, we conducted a user study to collect a new dataset enriched with users' explicit thinking. We investigate the impact of incorporating such human-like thinking on simulation performance and apply supervised fine-tuning (SFT) to teach LLMs to emulate both human thinking and actions. Our experiments span two dimensions in leveraging LLMs for user simulation: (1) with or without explicit thinking, and (2) with or without fine-tuning on the thinking-augmented dataset. The results demonstrate the feasibility and potential of incorporating human-like thinking in user simulations, though performance improvements on some metrics remain modest. We believe this exploration provides new avenues and inspirations for advancing user behavior modeling in search simulations.*

---

## ⌛️ Simulation

Make sure you are in the **main directory** (where `main.py` can be found).

Export your OpenAI API key first:

```
export OPENAI_API_KEY=<Your OpenAI API key>
```

Replace <Your OpenAI API key> with **your own OpenAI API key**.

#### Quick Start

By running the following command, you will start a toy simulation on the **KDD19** dataset with the default strategy **GPT-GPT**.

```
python main.py
```

This will simulate agent interactions using the GPT model for both **thought** and **action** generation.

#### Explore Various Recommender Settings

Our simulator supports different datasets, language models, and execution configurations. You can customize your simulation using command-line arguments. For example:

```
python main.py --simulation_name MyExp --dataset KDD19 --thought GPT --action GPT --execution_mode parallel --model gpt-4 --temperature 0.7
```

This command will start a simulation named `MyExp` using the **KDD19** dataset. The agent will use **GPT** to generate both thoughts and actions. The simulation will be executed in **parallel** mode using the **gpt-4** model with a temperature of **0.7**.

### Configurable Parameters

| Argument            | Description                                 | Default             | Choices                               |
| ------------------- | ------------------------------------------- | ------------------- | ------------------------------------- |
| `--simulation_name` | The name of one trial of simulation         | `GPT-GPT`           | *Any string*                          |
| `--dataset`         | Dataset to use                              | `KDD19`             | `UserStudy`, `TianGong`, `KDD19`      |
| `--prompt_name`     | The name of the prompt template             | `prompt`            | *Any string*                          |
| `--val_users`       | Whether to validate users                   | `True`              | *Boolean flag*                        |
| `--thought`         | Model for generating thought                | `GPT`               | `N`, `GPT`, `Llama`                   |
| `--action`          | Model for generating action                 | `GPT`               | `GPT`, `Llama`                        |
| `--execution_mode`  | Execution mode of the simulation            | `parallel`          | `serial`, `parallel`                  |
| `--llama_name`      | Name of the Llama model                     | `Llama3-no-thought` | `Llama3-no-thought`, `Llama3-thought` |
| `--model`           | GPT model to use                            | `gpt-3.5-turbo`     | `gpt-3.5-turbo`, `gpt-4`, etc.        |
| `--temperature`     | Sampling temperature for the language model | `0.0`               | *Any float value*                     |

> **Note**
> When using a LLaMA-based model, the model will be loaded from:
>
> ```
> /root/autodl-tmp/models/{llama_name}
> ```
>
> Make sure the fine-tuned LLaMA model is placed in the corresponding path.

Feel free to modify the arguments to suit your experimental needs and test different agent behaviors using various model and dataset configurations.

## 📂 Dataset

To investigate the impact of users' thought processes on search actions, we conducted a user study involving **31 participants**. Each participant was tasked with completing **ten search tasks**. To capture users' explicit thoughts before taking actions, we employed the think-aloud method, requiring participants to verbalize their thoughts prior to each action. The final dataset comprises **296 search sessions**.

Dataset statistics are shown in the following table.

|       | #Actions | #Thoughts | #Observations |
| ----- | -------- | --------- | ------------- |
| Query | 732      | 690       | 702           |
| Click | 1,425    | 1,063     | 1,285         |
| Stop  | 296      | 296       | 296           |

The `UserStudy` dataset is located at:

```
datasets/UserStudy/standard_format.json
```

This dataset is a JSON file containing a list of user interaction records. Each entry represents one user and includes demographic information, search behavior, and multi-task interaction logs.

#### Field Explanation

- **user_id**: Unique identifier for each user.
- **gender** / **age**: Demographic information.
- **search_frequency** / **search_history**: Self-reported search behavior.
- **task**: A dictionary of search tasks where each value contains:
  - `input_description`: The initial information need.
  - `pre_knowledge_scale`: Self-assessed knowledge (before search).
  - `pre_interest_scale`: Interest level before starting the task.
  - `pre_difficulty_scale`: Estimated task difficulty before search.
  - `question_answer`: Final answer or summary by the user.
  - `post_knowledge_scale`: Knowledge gain after the task.
  - `post_interest_scale`: Post-task interest level.
  - `post_difficulty_scale`: Actual difficulty felt during the task.
  - `post_query_difficulty_scale`: Perceived difficulty of queries.
  - `post_satisfaction_scale`: Satisfaction with the overall search.
  - `post_ending_ratio`: Reason for ending the search (e.g., solved, gave up).
  - **content**: A list of query interactions including:
    - `query`: The search query.
    - `thought`: Internal reasoning or information need.
    - `source`: Query source (e.g., real or generated).
    - `score`: User-assigned score.
    - `observation`: User's impression of the query's effectiveness.
    - `results`: List of result items with:
      - `title`, `url`, `snippet`: Snippets from retrieved documents.
      - `thought`: Thought triggered by the result.
      - `clicked`: Whether this result was clicked.
      - `observation`: Feedback after reading.

This dataset captures the full process of user search behaviors, reasoning, and satisfaction during multiple search tasks — making it ideal for simulating realistic user interactions.

## 🧾 Citation

If you find our work useful, please cite our paper:

```
@inproceedings{zhang2025exploring,
  title = {Exploring Human-Like Thinking in Search Simulations with Large Language Models},
  author = {Zhang, Erhan and Wang, Xingzhu and Gong, Peiyuan and Yang, Zixuan and Mao, Jiaxin},
  booktitle = {Proceedings of the 48th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  year = {2025}
}
```

## 🙏 Acknowledgements

This research was supported by the Natural Science Foundation of China (61902209, 62377044, U2001212), and Beijing Outstanding Young Scientist Program (NO. BJJWZYJH012019100020098), Intelligent Social Governance Platform, Major Innovation \& Planning Interdisciplinary Platform for the "Double-First Class" Initiative, Renmin University of China.
