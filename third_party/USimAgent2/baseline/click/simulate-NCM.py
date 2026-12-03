#%% import
import sys
import os
from simulation.data import Data
from sklearn.model_selection import KFold, train_test_split

sys.path.append(os.path.join(sys.path[-1], "baseline", "click"))

from pyclick.utils.Utils import Utils
from pyclick.click_models.task_centric.TaskCentricSearchSession import TaskCentricSearchSession
from pyclick.search_session.SearchResult import SearchResult


# Settings
dataset_list = ["UserStudy", "TianGong", "KDD19"]
dataset = 'TianGong'
n_splits = 10

# data pre-processing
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

for fold, (train_idx, test_idx) in enumerate(kf.split(sessions)):
    train_idx, valid_idx = train_test_split(train_idx, test_size=0.25, random_state=42)

    train_sessions = [sessions[i] for i in train_idx]
    train_queries = Utils.get_unique_queries(train_sessions)

    valid_sessions = Utils.filter_sessions([sessions[i] for i in valid_idx], train_queries)
    test_sessions = Utils.filter_sessions([sessions[i] for i in test_idx], train_queries)

    base_path = f'baseline/click/Neural_Click_Model/data/{dataset}_{fold}/'
    os.makedirs(base_path, exist_ok=True)

    legal_sessions = train_sessions + valid_sessions + test_sessions

    # session
    session_sid = {str(s): idx for idx, s in enumerate(set([session.task for session in legal_sessions]))}

    # query
    query_qid = {str(q): idx for idx, q in enumerate(set([session.query for session in legal_sessions]))}
    with open(base_path + 'query_qid.dict', 'w', encoding='utf-8') as file:
        file.write(str(query_qid))

    # url
    url_uid = {str(r): idx for idx, r in enumerate(set([result.id for session in legal_sessions for result in session.web_results]))}
    default_id = max(url_uid.values()) + 1
    url_uid["None"] = default_id

    with open(base_path + 'url_uid.dict', 'w', encoding='utf-8') as file:
        file.write(str(url_uid))

    # vtype
    vtype_vid = {'': 0, '0': 1}
    with open(base_path + 'vtype_vid.dict', 'w', encoding='utf-8') as file:
        file.write(str(vtype_vid))

    for session_name in ["train", "valid", "test"]:

        with open(base_path + f'{session_name}_per_query_quid.txt', 'w', encoding='utf-8') as file:
            for session in eval(f"{session_name}_sessions"):
                padding_len = 10 - len(session.web_results)

                sid = session_sid[str(session.task)]
                qid = query_qid[str(session.query)]
                uid = [url_uid[str(r.id)] for r in session.web_results] + [default_id] * padding_len
                vid = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
                c = [r.click for r in session.web_results] + [0] * padding_len

                write_list = [str(sid), str(qid), str(uid), str(vid), str(c)]
                file.write('\t'.join(write_list) + '\n')

#%% simulate
import sys
import os

sys.path.append(os.path.join(sys.path[-1], "baseline", "click"))

from Neural_Click_Model.run import *

n_splits = 10
# datasets = ["KDD19", "UserStudy", "TianGong"]
datasets = ["TianGong"]

for dataset in datasets:
    accuracies, precisions, recalls, f1_scores = [], [], [], []

    for fold in range(n_splits):
        base_args = ['--base_path', 'baseline/click/Neural_Click_Model/data/', '--dataset', f"{dataset}_{fold}",
                     '--model_dir', 'baseline/click/Neural_Click_Model/outputs/models/',
                     '--result_dir', 'baseline/click/Neural_Click_Model/outputs/results/',
                     '--summary_dir', 'baseline/click/Neural_Click_Model/outputs/summary/',
                     '--log_dir', 'baseline/click/Neural_Click_Model/outputs/log/',
                     ]
        args_train = ['--train', '--check_point', '20000'] + base_args
        args_test = ['--test', '--load_model', '20000'] + base_args

        run(args_train)
        accuracy, precision, recall, f1 = run(args_test)
        print(f"{dataset} {fold}: {accuracy}, {precision}, {recall}, {f1}")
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

    print(f"\nFinal Results ({n_splits}-Fold Average) for {dataset} dataset:")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1 Score: {results['f1']:.4f}\n")
