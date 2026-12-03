import tiktoken
from simulation.data import Data
from openai import OpenAI
import time
from typing import Tuple, Optional, List, Dict
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import transformers


class Agent:
    def __init__(self, args, data):
        self.args = args
        self.dataset: str = args.dataset
        self.data: Data = data
        self.separator = "----------<SEPARATOR>----------"
        self.thought: bool = args.thought != "N"
        if self.thought:
            self.prompt_path: str = "prompt/" + args.prompt_name + '-thought/'
        else:
            self.prompt_path: str = "prompt/" + args.prompt_name + '/'

        # llama
        self.llama: bool = args.thought == "Llama" or args.action == "Llama"
        if self.llama:
            self.llama_name: args.llama_name
            self.model_path = f"/root/autodl-tmp/models/{args.llama_name}"
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.llama_tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.llama_model = AutoModelForCausalLM.from_pretrained(self.model_path, torch_dtype=torch.float16).to(self.device)
            self.llama_model.eval()
            self.pipeline = transformers.pipeline(
                "text-generation",
                model=self.llama_model,
                tokenizer=self.llama_tokenizer,
                torch_dtype=torch.float16,
                device_map="auto",
            )

        # GPT
        self.api_key: str = args.api_key
        self.base_url: str = args.base_url
        self.model: str = args.model
        self.temperature: float = args.temperature
        self.max_tokens: int = 8000
        self.sensitive_words: List[str] = []

    def _check_tokens(self, prompt: str, sys_prompt: str = "") -> bool:
        encoding = tiktoken.encoding_for_model(self.model)
        return False if len(encoding.encode(sys_prompt + prompt)) > self.max_tokens else True

    def _check_sensitive_words(self, prompt: str, sys_prompt: str = "") -> Tuple[str, str]:
        for word in self.sensitive_words:
            regex = re.compile(re.escape(word), re.IGNORECASE)
            prompt = regex.sub("", prompt)
            sys_prompt = regex.sub("", sys_prompt)
        return prompt, sys_prompt

    def _extract_sensitive_words(self, error_message: str):
        match = re.search(r"sensitive words: (.+?) \(request id", error_message)
        if match:
            words = match.group(1)
            self.sensitive_words.extend([word.strip() for word in words.split(",")])

    def _reaction(self, llama: bool, prompt: str, sys_prompt: str = "") -> Tuple[Optional[str], bool]:
        if not self._check_tokens(prompt, sys_prompt):
            return None, False

        messages = [{"role": "user", "content": prompt}]
        if llama:
            prompt_llama = self.pipeline.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            terminators = [
                self.pipeline.tokenizer.eos_token_id,
                self.pipeline.tokenizer.convert_tokens_to_ids("<|eot_id|>")
            ]
            sequences = self.pipeline(
                prompt_llama,
                eos_token_id=terminators,
                max_new_tokens=300,
                return_full_text=False,
                pad_token_id=self.pipeline.model.config.eos_token_id
            )
            response = sequences[0]['generated_text']
            return response, True

        if sys_prompt:
            messages.insert(0, {"role": "system", "content": sys_prompt})

        print(messages)
        client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=50.0)

        response = None
        waiting_time = 0.1
        while response is None:
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature
                )
            except Exception as e:
                error_message = str(e)
                print(f"Error: {error_message}")

                if "sensitive words" in error_message:
                    self._extract_sensitive_words(error_message)
                    prompt, sys_prompt = self._check_sensitive_words(prompt, sys_prompt)
                    print(self.sensitive_words)
                    messages = [{"role": "user", "content": prompt}]
                    if sys_prompt:
                        messages.insert(0, {"role": "system", "content": sys_prompt})

                time.sleep(waiting_time)
                waiting_time = min(waiting_time * 2, 2)

        return response.choices[0].message.content, True

    def read_prompt(self, prompt_name: str, placeholders: Dict[str, str]) -> Tuple[str, str]:
        with open(self.prompt_path + prompt_name + ".txt", "r", encoding='utf-8') as f:
            prompt = f.read()

        if self.separator in prompt:
            sys_prompt, prompt = prompt.split(self.separator, 1)
        else:
            sys_prompt, prompt = "", prompt
        for k, v in placeholders.items():
            prompt = prompt.replace(k, v)

        prompt, sys_prompt = self._check_sensitive_words(prompt, sys_prompt)
        return prompt.strip(), sys_prompt.strip()

    def response_query(self, placeholders: Dict[str, str]) -> Tuple[str, Optional[str], bool]:
        write_logs = ""

        if self.thought:
            prompt, sys_prompt = self.read_prompt("query-thought", placeholders)
            write_logs += f"Thought sys prompt: {sys_prompt}\n"
            write_logs += f"Thought prompt: {prompt}\n"
            response, is_valid = self._reaction(self.args.thought == "Llama", prompt, sys_prompt)
            thought = "无"
            if is_valid:
                pattern = re.compile(r'思考[：:]\s*(.+)')
                matches = re.findall(pattern, response)
                if matches:
                    thought = matches[0]
                    if "<" in thought and ">" in thought:
                        thought = thought.replace("<", "").replace(">", "")
            placeholders["<思考>"] = thought
            write_logs += f"Thought: {thought}\n"

        prompt, sys_prompt = self.read_prompt("query", placeholders)
        write_logs += f"Query sys prompt: {sys_prompt}\n"
        write_logs += f"Query prompt: {prompt}\n"
        response, is_valid = self._reaction(self.args.action == "Llama", prompt, sys_prompt)

        if is_valid:
            pattern = re.compile(r'查询[：:]\s*(.+)')
            matches = re.findall(pattern, response)
            if matches:
                response = matches[0]
                if "<" in response and ">" in response:
                    response = response.replace("<", "").replace(">", "")
                write_logs += f"Query: {response}\n"
                return write_logs, response, True
        return write_logs, None, False

    def response_click(self, placeholders: Dict[str, str], n_results: int) -> Tuple[str, Optional[List[int]], bool]:
        write_logs = ""
        if self.thought:
            prompt, sys_prompt = self.read_prompt("click-thought", placeholders)
            write_logs += f"Thought sys prompt: {sys_prompt}\n"
            write_logs += f"Thought prompt: {prompt}\n"
            response, is_valid = self._reaction(self.args.thought == "Llama", prompt, sys_prompt)
            thought = "无"
            if is_valid:
                pattern = re.compile(r'思考[：:]\s*(.+)')
                matches = re.findall(pattern, response)
                if matches:
                    thought = matches[0]
                    if "<" in thought and ">" in thought:
                        thought = thought.replace("<", "").replace(">", "")
            placeholders["<思考>"] = thought
            write_logs += f"Thought: {thought}\n"

        prompt, sys_prompt = self.read_prompt("click", placeholders)
        write_logs += f"Click sys prompt: {sys_prompt}\n"
        write_logs += f"Click prompt: {prompt}\n"
        response, is_valid = self._reaction(self.args.action == "Llama", prompt, sys_prompt)

        if not is_valid:
            return write_logs, None, False
        pattern = re.compile(r'\d+')
        matches = re.findall(pattern, response)
        if matches:
            pred = [int(p) - 1 for p in matches]
            pred = [1 if r in pred else 0 for r in range(n_results)]
        else:
            pred = [0 for _ in range(n_results)]
        write_logs += f"Click: {pred}"
        return write_logs, pred, True

    def response_stop(self, placeholders: Dict[str, str]) -> Tuple[str, Optional[List[int]], bool]:
        write_logs = ""
        if self.thought:
            prompt, sys_prompt = self.read_prompt("stop-thought", placeholders)
            write_logs += f"Thought sys prompt: {sys_prompt}\n"
            write_logs += f"Thought prompt: {prompt}\n"
            response, is_valid = self._reaction(self.args.thought == "Llama", prompt, sys_prompt)
            thought = "无"
            if is_valid:
                pattern = re.compile(r'思考[：:]\s*(.+)')
                matches = re.findall(pattern, response)
                if matches:
                    thought = matches[0]
                    if "<" in thought and ">" in thought:
                        thought = thought.replace("<", "").replace(">", "")
            placeholders["<思考>"] = thought
            write_logs += f"Thought: {thought}\n"

        prompt, sys_prompt = self.read_prompt("stop", placeholders)
        write_logs += f"Sys prompt: {sys_prompt}\n"
        write_logs += f"Prompt: {prompt}\n"
        response, is_valid = self._reaction(self.args.action == "Llama", prompt, sys_prompt)

        if not is_valid:
            return write_logs, None, False
        pred = None
        if "继续搜索" in response:
            pred = 0
        elif "停止搜索" in response:
            pred = 1
        write_logs += f"Stop: {pred}"
        return write_logs, pred, pred is not None
