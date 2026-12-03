#%% import
import sys
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import KFold
from simulation.data import Data

sys.path.append(os.path.join(sys.path[-1], "baseline", "click"))

from pyclick.utils.Utils import Utils
from pyclick.click_models.task_centric.TaskCentricSearchSession import TaskCentricSearchSession
from pyclick.search_session.SearchResult import SearchResult


#%% Settings

dataset = 'TianGong'
n_splits = 10
model_list = ['PBM', 'UBM', 'DBN', 'DCM']

#%% train and evaluate
d = Data(dataset)

queries = [query["query"] for query in d.queries.values()]
results = [result["title"] + result["snippet"] for result in d.results.values()]

query2index = {query: idx for idx, query in enumerate(set(queries))}
result2index = {result: idx for idx, result in enumerate(set(results))}

sessions = []

for session_id, session in d.sessions.items():
    for query_id in session["query_ids"]:
        query = d.queries[query_id]
        session = TaskCentricSearchSession(session_id, query2index[query["query"]])

        for result_id in query["result_ids"]:
            result = d.results[result_id]["title"] + d.results[result_id]["snippet"]
            session.web_results.append(SearchResult(result2index[result], d.results[result_id]["clicked"]))

        session.web_results = session.web_results[:10]
        sessions.append(session)

kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

for model_name in model_list:
    accuracies, precisions, recalls, f1_scores = [], [], [], []
    for fold, (train_idx, test_idx) in enumerate(kf.split(sessions)):
        print(f"Starting fold {fold + 1}...")

        train_sessions = [sessions[i] for i in train_idx]
        test_sessions = [sessions[i] for i in test_idx]

        train_queries = Utils.get_unique_queries(train_sessions)
        test_sessions = Utils.filter_sessions(test_sessions, train_queries)

        exec(f"from pyclick.click_models.{model_name} import {model_name}")
        click_model = eval(f"{model_name}()")
        click_model.train(train_sessions)

        pred, true = [], []

        for test_session in test_sessions:
            click_probs = click_model.get_full_click_probs(test_session)
            pred.extend([1 if c > 0.5 else 0 for c in click_probs])
            true.extend([r.click for r in test_session.web_results])

        accuracy = accuracy_score(true, pred)
        precision = precision_score(true, pred)
        recall = recall_score(true, pred)
        f1 = f1_score(true, pred)

        accuracies.append(accuracy)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    results = {
        "accuracy": sum(accuracies) / n_splits,
        "precision": sum(precisions) / n_splits,
        "recall": sum(recalls) / n_splits,
        "f1": sum(f1_scores) / n_splits,
    }

    print(f"\nFinal Results ({n_splits}-Fold Average) for {model_name} model:")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1 Score: {results['f1']:.4f}\n")
