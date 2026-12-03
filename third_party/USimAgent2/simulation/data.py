import json
from itertools import count
import argparse
import numpy as np
from typing import Dict


class Data:
    def __init__(self, dataset: str, data_name: str = 'standard_format'):
        self.dataset: str = dataset
        self.dataset_path: str = 'datasets/' + self.dataset
        self.data_name: str = data_name
        self.users: Dict = dict()
        self.sessions: Dict = dict()
        self.queries: Dict = dict()
        self.results: Dict = dict()

        self.load_data()

        self.n_users: int = len(self.users)
        self.n_sessions: int = len(self.sessions)
        self.n_queries: int = len(self.queries)
        self.n_results: int = len(self.results)

        self.show_statistics()

    def load_data(self):
        user_id = count()
        session_id = count()
        query_id = count()
        result_id = count()

        task_description = {
            'UserStudy': {
                '1': "你对环保和可持续发展很感兴趣，想了解一些可持续生活方式的实践和建议。请根据搜索结果，提供三个可持续生活方式的实践和建议，并解释它们对环境的积极影响。",
                '2': "你对动物保护有浓厚的兴趣，想详细列举一些国际上知名的动物保护组织和它们的工作领域，以及做过的重大贡献。请根据搜索结果，介绍两个国际知名的动物保护组织和它们的主要工作领域，以及事迹。",
                '3': "你计划在家庭装修中使用智能家居系统，希望了解一些可行的智能家居方案和其优劣势。请根据搜索结果，列举几种智能家居系统，并选择其中一种并解释选择的理由。",
                '4': "你对素食主义产生兴趣，希望了解素食主义的益处、营养需求和一周的素食饮食计划。请根据搜索结果，提供三点素食主义的健康益处、素食者需要关注的营养因素以及一周的素食饮食建议。",
                '5': "你计划在家中搭建一个小型花园，希望了解适合室内种植的植物种类、养护方法和必备工具。请根据搜索结果，提供三种适合室内种植的植物，介绍它们的特点和养护要点，以及必备的种植工具。",
                '6': "你计划购买一台新的笔记本电脑，关心性能、轻便性和电池续航等方面。请根据搜索结果，选择两款性能良好，并且适用于大学生日常使用的笔记本电脑，并说明其特点以及理由。",
                '7': "你对中国古代历史感兴趣，想了解一些关于秦朝的资料，包括历史背景、重要人物和影响等方面。请根据搜索结果，提供秦朝历史的基本概述，包括建立背景、秦始皇等人物和秦朝的影响。",
                '8': "你的家人计划进行一次家庭健康检查，但不清楚从哪里开始，请为家人准备一份家庭健康检查清单，包括基本的体检项目和健康建议。请根据搜索结果，提供一份详细的家庭健康检查清单，包括常规体检项目和相关健康建议。",
                '9': "你是一位对计算机网络非常感兴趣的学生，想深入了解路由器的工作原理和网络数据的传输过程。请你根据搜索结果，解释路由器的工作原理，包括数据包的转发和路由选择算法，并简要描述路由器在网络中的作用和功能。",
                '10': "你最近发烧到39度，头晕腹泻并且四肢乏力，想通过搜索引擎了解自己患了什么疾病，如何引起的，以及如何治疗。请你根据搜索结果，给出可能患有的疾病的名称，是由什么引起的，以及如何治疗。"
            },
            'KDD19': {
                '1': "你所在的部门刚刚招聘了十个新员工，近期需要进行新员工培训。请查找一个适合新员工培训时采用，大约十人参与的破冰游戏的玩法，并根据搜索结果，讲出给你印象最深的1个破冰游戏的名称，并用一句话描述这个游戏需要做哪些准备。",
                '2': "你5月有一周的假期，想研究一下能去北京的周边哪些地方旅行。请从花费（包括交通、住宿和娱乐），价值（度假时可以进行那些活动）和方便程度三方面考虑，选择一个合适的旅行目的地，并根据搜索结果，列出你觉得可能可行的备选目的地，并且挑选出你觉得最好的一个地方，说说为什么。",
                '3': "你在清华大学附近，想买一辆死飞自行车，请查找可能的购买渠道，注意事项和价格区间。根据搜索结果，回答应该如何购买一辆死飞自行车，大概需要花多少钱",
                '4': "你准备乘坐飞机去美国留学，需要携带很多行李，所以想研究一下国际航班对手提行李的重量限制体积限制，对托运行李的重量限制体积限制，手提行李中能携带多少液体，哪些物品必须手提，哪些物品必须托运等信息。请你根据搜索结果，说三点国际航班手提行李的注意事项（重量、禁运物品等）。",
                '5': "你想要戒烟，想知道戒烟的好处，戒烟的副作用，有哪些有效的戒烟方式等信息。请你根据搜索过程中的收获，提三点戒烟的建议（例如：1. 应该保持规律的生活习惯）。",
                '6': "你对谷歌推出的一款“谷歌眼镜”很感兴趣，请查找这种产品的功能、使用方式、售价等信息，并根据搜索过程中的收获，简单说明谷歌眼镜的主要功能。",
                '7': "你想在香港购买一台iphone6，请查找大陆和香港的iphone6售价，如何在香港购买iphone，把iphone带回大陆是否需要缴纳关税，港版iphone是否支持大陆运营商网络等信息。请你根据搜索过程中的收获，说说港版iphone是否对大陆移动网络的支持情况等等。",
                '8': "冬天到了，你想去游泳，请查找清华大学游泳馆的所在地、开放时间、学生票价格、办理游泳卡价格等信息，并根据搜索结果，尽可能多地提供一些清华大学游泳馆的基本信息（地址、价格、时间等）",
                '9': "你最近对军事很感兴趣，所以想知道中国第一艘航母辽宁号的信息。请查找辽宁号的基本信息（如排水量，舰长，舷宽，船员人数，航速，武器装备等），辽宁号的历史，航母能起到的战略作用，相对于其他国家的航母，辽宁号的优势和劣势等信息"
            }
        }

        with open(self.dataset_path + f'/{self.data_name}.json', 'r', encoding='utf=8') as f:
            data = json.load(f)
            for user in data:
                # user_info
                current_user_id = next(user_id)
                self.users[current_user_id] = {
                    'gender': user.get('gender', None),
                    'age': user.get('age', None),
                    'search_frequency': user.get('search_frequency', None),
                    'search_history': user.get('search_history', None),
                    'session_ids': [],
                }

                # session_info
                for session_type, session in user['task'].items():
                    current_session_id = next(session_id)

                    if self.dataset in task_description:
                        description = task_description[self.dataset][session_type]
                    else:
                        description = session["description"]
                        session_type = str(current_session_id)

                    self.sessions[current_session_id] = {
                        'task_type': session_type,
                        'description': description,
                        'query_ids': [],
                    }
                    self.users[current_user_id]["session_ids"].append(current_session_id)

                    # query_info
                    for queries in session['content']:
                        current_query_id = next(query_id)
                        self.queries[current_query_id] = {
                            'query': queries.get('query', None),
                            'thought': queries.get('thought', None),
                            'observation': queries.get('observation', None),
                            'source': queries.get('source', None),
                            'result_ids': [],
                        }
                        self.sessions[current_session_id]["query_ids"].append(current_query_id)

                        # result_info
                        for result in queries['results']:
                            current_result_id = next(result_id)
                            self.results[current_result_id] = {
                                'title': result.get('title', None),
                                'snippet': result.get('snippet', None),
                                'clicked': result.get('clicked', None),
                                'thought': result.get('thought', None),
                                'observation': result.get('observation', None),
                            }
                            self.queries[current_query_id]["result_ids"].append(current_result_id)

    def show_statistics(self):
        print(f"dataset name: {self.dataset}")
        print(f"number of users: {self.n_users}")
        print(f"number of sessions: {self.n_sessions}")
        print(f"number of queries: {self.n_queries}")
        print(f"number of results: {self.n_results}")

        print(f"number of unique queries: {len(set(q['query'] for q in self.queries.values()))}")
        print(f"number of clicks: {sum([r['clicked'] for r in self.results.values()])}")
        print(f"number of session lens: {sum(len(s['query_ids']) for s in self.sessions.values()) / self.n_sessions}")
        print(f"number of query thoughts: {sum([1 if 'thought' in q and q['thought'] else 0 for q in self.queries.values()])}")

        print(f"number of result thoughts: {sum([1 if 'thought' in r and r['thought'] else 0 for r in self.results.values()])}")
        print(f"number of query-level observations: {sum([1 if 'observation' in q and q['observation'] else 0 for q in self.queries.values()])}")

        print(f"number of result-level observations: {sum([1 if 'observation' in r and r['observation'] else 0 for r in self.results.values()])}")

        # print(f"lens of result thoughts: {np.mean([len(r['thought']) for r in self.results.values() if 'thought' in r and r['thought']])}")

    def get_serps(self, query, clicked=0):
        results = [self.results[result_id] for result_id in query['result_ids'][:10]]
        if not clicked:
            serp_results = '\n'.join([f"<{idx + 1}> < {r['title']} > < 摘要: {r['snippet']} >" for idx, r in enumerate(results)])
        else:
            serp_results = '\n'.join([f"<{idx + 1}> < {r['title']} > < 摘要: {r['snippet']} >" for idx, r in enumerate(results) if r['clicked'] == 1])
        return serp_results

    def get_context(self, session):
        context = []

        for query_id in session['query_ids']:
            query = self.queries[query_id]
            context.append(f'<- 查询: {query["query"]} ->')
            context.append(f'<- 结果页面 ->\n{self.get_serps(query, clicked=1)}')

        return context


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    dataset = 'UserStudy'
    d = Data(dataset)
