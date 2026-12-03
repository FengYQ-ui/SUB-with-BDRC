import argparse
import os
from collections import defaultdict
import json
from simulation.data import Data
from simulation.Agent import Agent
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Dict, Any, List, Tuple
from evaluate_tools import *
from bert_score import BERTScorer, model2layers
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class Simulator:
    def __init__(self, args: argparse.Namespace):
        self.args: argparse.Namespace = args

        self.simulation_name: str = args.simulation_name
        self.execution_mode: str = args.execution_mode
        self.dataset: str = args.dataset
        self.val_users: bool = args.val_users
        self.storage_base_path: str = f"storage/{self.dataset}/{self.simulation_name}/"
        self.thought: bool = args.thought != "N"
        self.data: Data = Data(self.dataset)
        self.agent: Agent = Agent(self.args, self.data)

    def prepare_dir(self):
        def ensure_dir(dir_path: str):
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)

        ensure_dir(self.storage_base_path)
        ensure_dir(self.storage_base_path + "/logs")
        ensure_dir(self.storage_base_path + "/pred")
        with open(self.storage_base_path + "/args.txt", 'w') as f:
            json.dump(self.args.__dict__, f, indent=4)

    def write_log(self, text: str, session_id: int):
        with open(self.storage_base_path + f"/logs/log_{session_id}.txt", "a", encoding='utf-8') as f:
            f.write(text + "\n")

    def write_output(self, output: Dict[int, Any], file_name: str):
        with open(self.storage_base_path + f"/pred/{file_name}.json", "w", encoding='utf-8') as f:
            json.dump(output, f, indent=4, ensure_ascii=False)

    def read_output(self, file_name: str):
        with open(self.storage_base_path + f"/pred/{file_name}.json", "r", encoding='utf-8') as f:
            return json.load(f)

    def write_eval(self, eval_values: Dict[str, float], eval_name: str):
        with open(self.storage_base_path + f"/eval.txt", "a", encoding='utf-8') as f:
            f.write(f"===== {eval_name} =====\n")
            for name, value in eval_values.items():
                f.write(f"{name}: {value:.4f}\n")
            f.write("\n")

    def get_history_str(self, query_observations):
        return "\n" + "\n".join(
            f"< 查询: {query} >\n< 结果页面: {results} >" for query, results in query_observations)

    async def validate_one_session_p(self, session_id: int, loop, executor) -> Tuple[List, List, List, int]:
        session = self.data.sessions[session_id]
        self.write_log(f"SESSION ID: {session_id}", session_id)
        self.write_log(f"SESSION DESCRIPTION: {session['description']}", session_id)

        validate_query, validate_click, validate_stop = [], [], []

        queries = [query for query_id, query in self.data.queries.items() if query_id in session["query_ids"]]
        query_observations = []

        for idx, query in enumerate(queries):
            self.write_log(f"\n\n========== STEP {idx} ==========", session_id)

            true_query = query["query"]
            true_click = [result["clicked"] for result_id, result in self.data.results.items() if
                          result_id in query["result_ids"]]
            true_stop = 1 if idx == len(queries) - 1 else 0

            # query
            observation_str = self.get_history_str(query_observations)

            placeholders = {
                "<任务描述>": session["description"],
                "<观察>": observation_str if observation_str.strip() else "无"
            }
            write_logs, response, is_valid = await loop.run_in_executor(executor, self.agent.response_query, placeholders)

            self.write_log(f"\n ===== Query generate =====", session_id)
            self.write_log(f"{write_logs}", session_id)
            self.write_log(f"TRUE THOUGHT: {query['thought' if 'thought' in query else '无']}", session_id)
            self.write_log(f"TRUE QUERY: {true_query}", session_id)

            validate_query.append([true_query, response] if is_valid else [true_query, ""])

            # click
            serp = self.data.get_serps(query)
            placeholders = {
                "<任务描述>": session["description"],
                "<查询>": query["query"],
                "<观察>": observation_str if observation_str.strip() else "无",
                "<搜索引擎结果页面>": serp
            }
            write_logs, response, is_valid = await loop.run_in_executor(executor, self.agent.response_click,
                                                                        placeholders, len(query["result_ids"]))

            self.write_log("\n===== Click generate =====", session_id)
            self.write_log(f"{write_logs}", session_id)
            self.write_log(f"TRUE CLICK: {true_click}", session_id)

            validate_click.append([true_click, response] if is_valid else [true_click, []])

            result_str = self.data.get_serps(query, clicked=1)
            query_observations.append([query["query"], result_str])

            observation_str = self.get_history_str(query_observations)

            # stop
            placeholders = {
                "<任务描述>": session["description"],
                "<观察>": observation_str
            }
            write_logs, response, is_valid = await loop.run_in_executor(executor, self.agent.response_stop, placeholders)

            self.write_log(f"\n===== Stop generate =====", session_id)
            self.write_log(f"{write_logs}", session_id)
            self.write_log(f"TRUE STOP: {true_stop}", session_id)

            validate_stop.append([true_stop, response] if is_valid else [true_stop, []])

        return validate_query, validate_click, validate_stop, session_id

    def validate_one_session_s(self, session_id: int) -> Tuple[List, List, List, int]:
        session = self.data.sessions[session_id]
        self.write_log(f"SESSION ID: {session_id}", session_id)
        self.write_log(f"SESSION DESCRIPTION: {session['description']}", session_id)

        validate_query, validate_click, validate_stop = [], [], []

        queries = [query for query_id, query in self.data.queries.items() if query_id in session["query_ids"]]
        query_observations = []

        for idx, query in enumerate(queries):
            self.write_log(f"\n\n========== STEP {idx} ==========", session_id)

            true_query = query["query"]
            true_click = [result["clicked"] for result_id, result in self.data.results.items() if
                          result_id in query["result_ids"]]
            true_stop = 1 if idx == len(queries) - 1 else 0

            # query
            observation_str = self.get_history_str(query_observations)

            placeholders = {
                "<任务描述>": session["description"],
                "<观察>": observation_str if observation_str.strip() else "无"
            }

            write_logs, response, is_valid = self.agent.response_query(placeholders)
            self.write_log(f"\n===== Query generate =====", session_id)
            self.write_log(f"{write_logs}", session_id)
            self.write_log(f"True Thought: {query['thought' if 'thought' in query else '无']}", session_id)
            self.write_log(f"True query: {true_query}", session_id)

            validate_query.append([true_query, response] if is_valid else [true_query, ""])

            # click
            serp = self.data.get_serps(query)
            placeholders = {
                "<任务描述>": session["description"],
                "<查询>": query["query"],
                "<观察>": observation_str if observation_str.strip() else "无",
                "<搜索引擎结果页面>": serp
            }
            write_logs, response, is_valid = self.agent.response_click(placeholders, len(query["result_ids"]))

            self.write_log("\n===== Click generate =====", session_id)
            self.write_log(f"{write_logs}", session_id)
            self.write_log(f"True click: {true_click}", session_id)

            validate_click.append([true_click, response] if is_valid else [true_click, []])

            result_str = self.data.get_serps(query, clicked=1)
            query_observations.append([query["query"], result_str])

            observation_str = self.get_history_str(query_observations)

            # stop
            placeholders = {
                "<任务描述>": session["description"],
                "<观察>": observation_str
            }
            write_logs, response, is_valid = self.agent.response_stop(placeholders)

            self.write_log(f"\n===== Stop generate =====", session_id)
            self.write_log(f"{write_logs}", session_id)
            self.write_log(f"TRUE STOP: {true_stop}", session_id)

            validate_stop.append([true_stop, response] if is_valid else [true_stop, []])

        return validate_query, validate_click, validate_stop, session_id

    async def validate_all_agents_p(self, nums: Optional[int] = None):
        loop = asyncio.get_event_loop()
        executor = ThreadPoolExecutor()
        tasks = []

        session_ids = [session_id for session_id in self.data.sessions.keys()]

        simu_session_id = session_ids[:nums] if nums else session_ids

        for session_id in simu_session_id:
            tasks.append(self.validate_one_session_p(session_id, loop, executor))

        validate_query, validate_click, validate_stop = defaultdict(list), defaultdict(list), defaultdict(list)

        for coro in asyncio.as_completed(tasks):
            query, click, stop, session_id = await coro
            validate_query[session_id] = query
            validate_click[session_id] = click
            validate_stop[session_id] = stop

        self.write_output(validate_query, "query")
        self.write_output(validate_click, "click")
        self.write_output(validate_stop, "stop")

    def validate_all_agents_s(self, nums: Optional[int] = None):
        session_ids = [session_id for session_id in self.data.sessions.keys()]

        simu_session_id = session_ids[:nums] if nums else session_ids

        validate_query, validate_click, validate_stop = defaultdict(list), defaultdict(list), defaultdict(list)

        for session_id in simu_session_id:
            query, click, stop, session_id = self.validate_one_session_s(session_id)

            validate_query[session_id] = query
            validate_click[session_id] = click
            validate_stop[session_id] = stop

        self.write_output(validate_query, "query")
        self.write_output(validate_click, "click")
        self.write_output(validate_stop, "stop")

    def validate_all_agents(self):
        if self.execution_mode == 'parallel':
            asyncio.run(self.validate_all_agents_p())
        elif self.execution_mode == 'serial':
            self.validate_all_agents_s()

    def generate_prompt_nt(self):
        prompts = []

        for session in self.data.sessions.values():
            queries = [query for query_id, query in self.data.queries.items() if query_id in session["query_ids"]]
            query_observations = []

            for idx, query in enumerate(queries):
                observation_str = self.get_history_str(query_observations)
                placeholders = {
                    "<任务描述>": session["description"],
                    "<观察>": observation_str if observation_str.strip() else "无"
                }
                query_prompt, _ = self.agent.read_prompt("query", placeholders)
                prompts.append({
                    "instruction": query_prompt,
                    "input": "",
                    "output": "查询：" + query["query"]
                })

                # click
                serp = self.data.get_serps(query)
                results = [result for result_id, result in self.data.results.items() if
                           result_id in query["result_ids"]]

                observation_str = self.get_history_str(query_observations)
                placeholders = {
                    "<任务描述>": session["description"],
                    "<查询>": query["query"],
                    "<观察>": observation_str if observation_str.strip() else "无",
                    "<搜索引擎结果页面>": serp
                }
                click_prompt, _ = self.agent.read_prompt("click", placeholders)
                prompts.append({
                    "instruction": click_prompt,
                    "input": "",
                    "output": "点击：" + ','.join(
                        [str(int(i) + 1) for i, result in enumerate(results) if result["clicked"]])
                })

                result_str = self.data.get_serps(query, clicked=1)
                query_observations.append([query["query"], result_str])

                # stop
                observation_str = self.get_history_str(query_observations)
                placeholders = {
                    "<任务描述>": session["description"],
                    "<观察>": observation_str if observation_str.strip() else "无"
                }
                stop_prompt, _ = self.agent.read_prompt("stop", placeholders)
                prompts.append({
                    "instruction": stop_prompt,
                    "input": "",
                    "output": "判断：" + ("停止搜索" if idx == len(queries) - 1 else "继续搜索")
                })

        def ensure_dir(dir_path: str):
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)

        ensure_dir("prompt/dataset")
        with open("prompt/dataset/training-no-thought.json", "w", encoding='utf=8') as f:
            json.dump(prompts, f, ensure_ascii=False, indent=4)

    def generate_prompt_t(self):
        prompts = []

        for session in self.data.sessions.values():
            queries = [query for query_id, query in self.data.queries.items() if query_id in session["query_ids"]]
            query_observations = []

            for idx, query in enumerate(queries):
                # query
                if "thought" in query and query["thought"]:
                    observation_str = self.get_history_str(query_observations)

                    placeholders = {
                        "<任务描述>": session["description"],
                        "<观察>": observation_str if observation_str.strip() else "无"
                    }
                    query_thought_prompt, _ = self.agent.read_prompt("query-thought", placeholders)
                    prompts.append({
                        "instruction": query_thought_prompt,
                        "input": "",
                        "output": "思考：" + query["thought"]
                    })

                    placeholders = {
                        "<任务描述>": session["description"],
                        "<观察>": observation_str if observation_str.strip() else "无",
                        "<思考>": query["thought"]
                    }
                    query_prompt, _ = self.agent.read_prompt("query", placeholders)
                    prompts.append({
                        "instruction": query_prompt,
                        "input": "",
                        "output": "查询：" + query["query"]
                    })

                # click
                serp = self.data.get_serps(query)
                results = [result for result_id, result in self.data.results.items() if
                           result_id in query["result_ids"]]

                n_result_thoughts = len(
                    [result["thought"] for result in results if "thought" in result and result["thought"]])
                if n_result_thoughts:
                    result_thoughts = ""
                    for rank, result in enumerate(results):
                        if "thought" in result and result["thought"]:
                            result_thoughts += f"{result['thought']}，所以我点击第{rank + 1}个页面：<{result['title']}>；"

                    observation_str = self.get_history_str(query_observations)
                    placeholders = {
                        "<任务描述>": session["description"],
                        "<查询>": query["query"],
                        "<观察>": observation_str if observation_str.strip() else "无",
                        "<搜索引擎结果页面>": serp
                    }
                    click_thought_prompt, _ = self.agent.read_prompt("click-thought", placeholders)
                    prompts.append({
                        "instruction": click_thought_prompt,
                        "input": "",
                        "output": "思考：" + result_thoughts
                    })

                    placeholders = {
                        "<任务描述>": session["description"],
                        "<查询>": query["query"],
                        "<观察>": observation_str if observation_str.strip() else "无",
                        "<搜索引擎结果页面>": serp,
                        "<思考>": result_thoughts
                    }
                    click_prompt, _ = self.agent.read_prompt("click", placeholders)
                    prompts.append({
                        "instruction": click_prompt,
                        "input": "",
                        "output": "点击：" + ','.join(
                            [str(int(i) + 1) for i, result in enumerate(results) if result["clicked"]])
                    })

                result_str = self.data.get_serps(query, clicked=1)
                query_observations.append([query["query"], result_str])

                # stop
                observation_str = self.get_history_str(query_observations)
                placeholders = {
                    "<任务描述>": session["description"],
                    "<观察>": observation_str if observation_str.strip() else "无"
                }
                stop_thought_prompt, _ = self.agent.read_prompt("stop-thought", placeholders)

                stop_thoughts = ""
                if idx == len(queries) - 1:
                    stop_thoughts = "当前的观察已经满足任务需求，我将停止搜索。"
                elif "thought" in queries[idx + 1] and queries[idx + 1]["thought"]:
                    stop_thoughts = queries[idx + 1]["thought"]

                if stop_thoughts:
                    prompts.append({
                        "instruction": stop_thought_prompt,
                        "input": "",
                        "output": "思考：" + stop_thoughts
                    })

                    placeholders = {
                        "<任务描述>": session["description"],
                        "<观察>": observation_str if observation_str.strip() else "无",
                        "<思考>": stop_thoughts
                    }
                    stop_prompt, _ = self.agent.read_prompt("stop", placeholders)
                    prompts.append({
                        "instruction": stop_prompt,
                        "input": "",
                        "output": "判断：" + ("停止搜索" if idx == len(queries) - 1 else "继续搜索")
                    })

        def ensure_dir(dir_path: str):
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)

        ensure_dir("prompt/dataset")
        with open("prompt/dataset/training-thought.json", "w", encoding='utf=8') as f:
            json.dump(prompts, f, ensure_ascii=False, indent=4)

    def generate_prompt(self):
        if self.thought:
            self.generate_prompt_t()
        else:
            self.generate_prompt_nt()

    def evaluate_queries(self, validate_query):
        eval_dict = {}
        scorer = BERTScorer(model_type="model/bert-base-chinese", lang="zh", batch_size=1,
                            num_layers=model2layers["bert-base-chinese"])
        tokenizer = AutoTokenizer.from_pretrained('model/360Zhinao-search')
        model = AutoModel.from_pretrained('model/360Zhinao-search')

        true, pred = ([query[0].strip() for session in validate_query.values() for query in session if query[0].strip() and query[1].strip()],
                      [query[1].strip() for session in validate_query.values() for query in session if query[0].strip() and query[1].strip()])

        eval_dict["bleu_score"] = np.mean([bleu(t, p) for t, p in zip(true, pred) if t and p])
        eval_dict["bert_score"] = np.mean([bert(t, p, scorer) for t, p in zip(true, pred) if t and p])

        if self.dataset in ['KDD19', 'UserStudy']:
            query_task_true = defaultdict(list)
            query_task_pred = defaultdict(list)
            for session_id, session in validate_query.items():
                task_type = self.data.sessions[int(session_id)]["task_type"]
                for query in session:
                    if query[0].strip() and query[1].strip():
                        query_task_true[task_type].append(query[0].strip())
                        query_task_pred[task_type].append(query[1].strip())

            true_emb = {task_type: emb(queries, tokenizer, model) for task_type, queries in query_task_true.items()}
            pred_emb = {task_type: emb(queries, tokenizer, model) for task_type, queries in query_task_pred.items()}

            mauve_score = [mauve(true_emb[task_type], pred_emb[task_type]) for task_type in true_emb]
            eval_dict["mauve_score"] = np.mean(mauve_score)

            fid_score = [fid(true_emb[task_type], pred_emb[task_type]) for task_type in true_emb]
            eval_dict["fid_score"] = np.mean(fid_score)

        self.write_eval(eval_dict, "Query")

    def evaluate_clicks(self, validate_click):
        true, pred = [], []
        for session in validate_click.values():
            for clicks in session:
                if clicks[0] and clicks[1]:
                    true.extend(clicks[0])
                    pred.extend(clicks[1])

        self.write_eval({
            "accuracy": accuracy_score(true, pred),
            "precision": precision_score(true, pred),
            "recall": recall_score(true, pred),
            "f1": f1_score(true, pred)
        }, "Click")

    def evaluate_stops(self, validate_stop):
        true, pred = (
        [stop[0] for session in validate_stop.values() for stop in session if stop[0] in [0, 1] and stop[1] in [0, 1]],
        [stop[1] for session in validate_stop.values() for stop in session if stop[0] in [0, 1] and stop[1] in [0, 1]])

        self.write_eval({
            "accuracy": accuracy_score(true, pred),
            "precision": precision_score(true, pred),
            "recall": recall_score(true, pred),
            "f1": f1_score(true, pred)
        }, "Stop")

    def hist_clicks(self, validate_click):
        position_true, position_pred = defaultdict(list), defaultdict(list)
        for session in validate_click.values():
            for clicks in session:
                for idx, c in enumerate(clicks[0]):
                    position_true[idx].append(c)
                for idx, c in enumerate(clicks[1]):
                    position_pred[idx].append(c)
        position_true = {position: sum(position_true[position]) for position in position_true}
        position_pred = {position: sum(position_pred[position]) for position in position_pred}
        print(position_true)
        print(position_pred)

    def evaluate(self):
        self.evaluate_queries(self.read_output("query"))
        self.evaluate_clicks(self.read_output("click"))
        self.evaluate_stops(self.read_output("stop"))

    def execute(self):
        self.prepare_dir()

        if self.val_users:
            self.validate_all_agents()
            # self.generate_prompt()
            self.evaluate()
            # self.hist_clicks(self.read_output("click"))
