# -*- coding: utf-8 -*-
import os
import argparse
from dotenv import load_dotenv
from simulation.Simulator import Simulator


def parse_arguments(api_args):
    parser = argparse.ArgumentParser()

    parser.add_argument('--simulation_name', type=str, default='GPT-GPT',
                        help='The name of one trial of simulation.')

    parser.add_argument('--dataset', type=str, default='KDD19',
                        choices=['UserStudy', 'TianGong', 'KDD19'],
                        help='Dataset to use.')

    parser.add_argument('--prompt_name', type=str, default='prompt',
                        help='The name of one trial of simulation.')

    parser.add_argument("--val_users", action="store_true", default=True,
                        help="whether to validate users")

    parser.add_argument("--thought", type=str, default='GPT',
                        choices=['N', 'GPT', 'Llama'], help="how to generate thought")
    parser.add_argument("--action", type=str, default='GPT',
                        choices=['GPT', 'Llama'], help="how to generate action")

    parser.add_argument('--execution_mode', type=str, default='parallel',
                        choices=['serial', 'parallel'],
                        help='Specify execution mode: serial or parallel.')

    # llama model settings
    parser.add_argument('--llama_name', type=str, default='Llama3-no-thought',
                        help='llama name')
    # GPT model settings
    parser.add_argument('--model', type=str, default='gpt-3.5-turbo',
                        help='GPT model to use.')
    parser.add_argument('--temperature', type=float, default=0.0,
                        help='model temperature')
    parser.add_argument('--api_key', type=str, help='REDACTED_SET_VIA_ENVIRONMENT')
    parser.add_argument('--base_url', type=str, help='OpenAI API base url.')

    return parser.parse_args(api_args)


if __name__ == "__main__":
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = os.getenv("OPENAI_API_BASE")

    api_args = ['--api_key', api_key, '--base_url', api_base]
    args = parse_arguments(api_args)

    s = Simulator(args)
    s.execute()
