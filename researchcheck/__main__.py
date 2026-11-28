import argparse
import json
import sys
from pathlib import Path

if sys.version_info < (3, 10):
    raise SystemExit('ResearchCheck/LangGraph 需要 Python 3.10+。请先 source .venv/bin/activate，再运行 python -m researchcheck。')

from .models import load_spec
from .store import Store
from .workflow import run_task, resume_task


def main(argv=None):
    parser = argparse.ArgumentParser(description="ResearchCheck: 本地论文—代码核验")
    parser.add_argument("--state-dir", help="临时工作现场，不改变日常设置")
    parser.add_argument('--set-workspace', help='设置固定日常工作现场，然后退出；不搬迁或合并旧数据')
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("chat", help="持续交互：输入论文标题与问题，q / Esc / 退出结束")
    code = commands.add_parser('code-check', help='只读分析GitHub或本地仓库，生成受限试跑计划')
    code.add_argument('source')
    code.add_argument('--ref', help='GitHub仓库的完整40位commit SHA')
    code.add_argument('--paper-task-id', help='关联已读论文任务，不代表自动确认官方归属')
    code_run = commands.add_parser('code-run', help='在Docker中执行已经保存的代码检查计划')
    code_run.add_argument('check_id')
    code_run.add_argument('--plan', type=int, default=1)
    code_run.add_argument('--timeout', type=int, default=120)
    code_run.add_argument('--memory', type=int, default=2048)
    code_run.add_argument('--retry', action='store_true', help='明确重试失败/中断的试跑，保留旧记录')
    code_report = commands.add_parser('code-report', help='查看已保存的代码检查与报告位置')
    code_report.add_argument('check_id')
    code_env = commands.add_parser('code-env', help='检查Docker与受控运行镜像')
    code_env.add_argument('--prepare', action='store_true', help='显式下载/构建固定CPU依赖镜像')
    subscribe = commands.add_parser('subscribe', help='创建论文主题订阅（只保存配置，不联网）')
    subscribe.add_argument('name')
    subscribe.add_argument('--term', action='append', required=True, help='搜索词，可重复；英文词用于检索英文论文')
    subscribe.add_argument('--exclude', action='append', default=[], help='排除词，可重复')
    subscribe.add_argument('--top', type=int, default=5, help='每次最多入选篇数')
    subscribe.add_argument('--description', default='')
    subscribe.add_argument('--ranking', choices=('keyword', 'model'), default='keyword')
    subscribe.add_argument('--focus', choices=('methods', 'applications', 'all'))
    subscribe.add_argument('--priority', action='append', default=[])
    subscribe.add_argument('--secondary', action='append', default=[])
    subscribe.add_argument('--deprioritize', action='append', default=[])
    commands.add_parser('subscriptions', help='列出已保存的主题订阅')
    update = commands.add_parser('update', help='手动更新；按订阅选择关键词或模型辅助筛选')
    update.add_argument('--days', type=int, default=7)
    update.add_argument('--subscription', type=int, help='只更新某个订阅编号，默认更新全部')
    update.add_argument('--retry-ranking', action='store_true', help='明确允许重新调用模型；旧请求可能已计费，保留旧收据')
    inbox = commands.add_parser('inbox', help='查看本地论文推荐列表，不是真实邮箱')
    inbox.add_argument('--limit', type=int, default=50)
    inbox.add_argument('--subscription', type=int)
    inbox_read = commands.add_parser('inbox-read', help='按最近一次收件箱列表编号读取全文，默认离线分析')
    inbox_read.add_argument('number', type=int)
    inbox_read.add_argument('--question', default='提取论文的方法和实验条件，保留来源位置')
    read = commands.add_parser("read", help="按论文标题在线检索并获取全文，无需本地文档")
    read.add_argument("title")
    read.add_argument("--question", default="提取论文的方法和实验条件，保留来源位置")
    read.add_argument("--select", help="存在歧义时指定候选完整 arXiv ID")
    read.add_argument("--search-only", action="store_true", help="只列候选，不下载全文")
    read.add_argument('--save-dir', help='获取全文后额外保存到指定目录')
    read.add_argument('--save-format', choices=('original', 'pdf'), default='original')
    links = commands.add_parser('links', help='提取已读论文中的GitHub链接')
    links.add_argument('task_id')
    download = commands.add_parser('download', help='将已读论文保存到指定目录')
    download.add_argument('task_id')
    download.add_argument('--directory', required=True)
    download.add_argument('--format', choices=('original', 'pdf'), default='original')
    start = commands.add_parser("run", help="从 JSON 建立并执行新任务")
    start.add_argument("spec")
    resume = commands.add_parser("resume", help="恢复检查点；不自动重跑已完成步骤")
    resume.add_argument("task_id")
    resume.add_argument("--retry", action="store_true", help="显式重试失败验证（预算内）")
    commands.add_parser("list", help="查看任务")
    show = commands.add_parser("show", help="查看配置与事件")
    show.add_argument("task_id")
    graph = commands.add_parser('graph', help='查看LangGraph执行线程、检查点与本地图文件')
    graph.add_argument('task_id')
    revise = commands.add_parser("revise", help="记录配置修复差异并失效相关步骤")
    revise.add_argument("task_id")
    revise.add_argument("spec")
    revise.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    from .workspace_location import load_workspace, save_workspace, choose_workspace, PROJECT_ROOT
    from .interactive import ExitSession
    try:
        if args.set_workspace:
            if args.state_dir or args.command:
                raise ValueError('--set-workspace 请单独使用')
            print('日常工作现场已保存：' + str(save_workspace(args.set_workspace)))
            print('以后直接运行 researchcheck 或 python -m researchcheck。')
            return 0
        location = Path(args.state_dir).expanduser() if args.state_dir else load_workspace()
        if location is None:
            location = choose_workspace() if args.command in (None, 'chat') else PROJECT_ROOT / '.researchcheck'
    except (EOFError, KeyboardInterrupt, ExitSession):
        return 0
    except (OSError, ValueError) as error:
        print('ResearchCheck: ' + str(error), file=sys.stderr)
        return 1
    store = Store(location)
    try:
        if args.command in (None, "chat"):
            from .interactive import run_session
            return run_session(store)
        elif args.command == 'code-check':
            from .code_check import check_repository
            result = check_repository(store, args.source, args.ref, args.paper_task_id)
        elif args.command == 'code-run':
            from .code_runtime import run_check
            result = run_check(store, args.check_id, args.plan,
                               {'timeout_seconds': args.timeout, 'memory_mb': args.memory}, args.retry)
        elif args.command == 'code-report':
            from .code_check import get_check
            result = get_check(store, args.check_id)
        elif args.command == 'code-env':
            from .code_runtime import runtime_status, prepare_runtime
            result = prepare_runtime(store) if args.prepare else runtime_status()
            result['status'] = 'ready' if result['available'] else 'blocked'
        elif args.command == 'subscribe':
            from .subscriptions import create_subscription
            profile = None
            if args.ranking == 'model' or args.focus or args.priority or args.secondary or args.deprioritize:
                from .interest_profile import validate_profile
                profile = validate_profile({'version': 1, 'topic': args.name, 'priorities': args.priority,
                    'secondary_interests': args.secondary, 'deprioritized_interests': args.deprioritize,
                    'strict_exclusions': [], 'focus': args.focus or 'all',
                    'concepts': [{'name': args.name, 'aliases': args.term}], 'related_directions': []})
            result = create_subscription(store, args.name, args.term, description=args.description,
                                         exclude_terms=args.exclude, top_n=args.top, profile=profile,
                                         ranking_mode=args.ranking)
        elif args.command == 'subscriptions':
            from .subscriptions import list_subscriptions
            result = list_subscriptions(store)
        elif args.command == 'update':
            from .subscriptions import update_subscriptions
            from .model_config import ModelSession
            result = update_subscriptions(store, subscription_id=args.subscription, days=args.days,
                                          model_session=ModelSession(store.root), retry_ranking=args.retry_ranking)
        elif args.command == 'inbox':
            from .subscriptions import list_inbox, set_inbox_view
            rows = list_inbox(store, limit=args.limit, subscription_id=args.subscription)
            set_inbox_view(store, [row['id'] for row in rows])
            result = {'meaning': '本地待阅读列表，不是邮箱；标题与摘要筛选，未自动阅读全文',
                      'papers': [dict(row, number=i) for i, row in enumerate(rows, 1)]}
        elif args.command == 'inbox-read':
            from .subscriptions import get_inbox_view, get_inbox, mark_opened
            from .discovery import read_title
            from .session_memory import SessionMemory
            view = get_inbox_view(store)
            if not 1 <= args.number <= len(view):
                raise ValueError('请先运行 inbox 查看列表，再使用列表中的编号')
            entry = get_inbox(store, view[args.number - 1]['id'])
            result = read_title(entry['paper']['id'], store, args.question)
            if result.get('task_id') and store.stage(result['task_id'], 'ingest'):
                mark_opened(store, entry['id'], result['task_id'])
                SessionMemory(store.root).set_current(result['task_id'], args.question)
        elif args.command == "read":
            from .discovery import read_title
            result = read_title(args.title, store, args.question, args.select, args.search_only)
            if args.save_dir and result.get('task_id'):
                from .paper_assets import export_paper
                result['download'] = export_paper(store, result['task_id'], args.save_dir, args.save_format)
        elif args.command == 'links':
            from .paper_assets import inspect_links
            result = inspect_links(store, args.task_id)
        elif args.command == 'download':
            from .paper_assets import export_paper
            result = export_paper(store, args.task_id, args.directory, args.format)
        elif args.command == "run":
            task = store.create(load_spec(args.spec))
            print("task_id=" + task["id"], file=sys.stderr, flush=True)
            result = run_task(store, task["id"])
        elif args.command == "resume":
            result = resume_task(store, args.task_id, retry=args.retry)
        elif args.command == "list":
            result = store.list()
        elif args.command == "show":
            result = {"task": store.get(args.task_id), "events": store.events(args.task_id)}
        elif args.command == 'graph':
            store.get(args.task_id)
            result = {'engine': 'langgraph', 'workflow': store.stage(args.task_id, 'graph_workflow'),
                      'qa': store.stage(args.task_id, 'graph_qa'), 'diagrams': str(store.root / 'graphs'),
                      'note': '无graph记录表示此任务尚未经过新版图执行；原产物仍保留。'}
        else:
            store.revise(args.task_id, load_spec(args.spec), args.reason)
            result = {"task_id": args.task_id, "status": "revised", "next": "resume " + args.task_id}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2 if isinstance(result, dict) and result.get("status") in ('needs_attention', 'failed', 'partial', 'blocked') else 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print("ResearchCheck: " + str(error), file=sys.stderr)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
