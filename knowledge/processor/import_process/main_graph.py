import json

from langgraph.constants import END
from langgraph.graph import StateGraph

from knowledge.processor.import_process.base import setup_logging
from knowledge.processor.import_process.nodes import entry_node
from knowledge.processor.import_process.nodes.entry_node import EntryNode
from knowledge.processor.import_process.nodes.pdf_to_md_node import PdfToMdNode
from knowledge.processor.import_process.state import ImportGraphState, create_default_state


def creat_import_graph() ->StateGraph:
    # 1.定义状态图 固定工作流的所有节点
    graph_pineline = StateGraph(ImportGraphState)

    # 2.定义节点
    # 2.1 入口节点
    graph_pineline.set_entry_point("entry_node")
    # 2.2 添加剩下的节点
    nodes = {
        "entry_node": EntryNode(),
        "pdf_to_md_node": PdfToMdNode(),
    }
    for node_name, node in nodes.items():
        graph_pineline.add_node(node_name, node)

    # 3.定义边
    graph_pineline.add_edge("entry_node", "pdf_to_md_node")
    graph_pineline.add_edge("pdf_to_md_node", END)

    # 4.编译
    return graph_pineline.compile()


graph_app = creat_import_graph()

def run_import_graph(import_file_path:str, file_dir:str):
    # 1.初始化状态
    state = {
        "import_file_path": import_file_path,
        "file_dir": file_dir
    }

    init_state = create_default_state(**state)

    # 2.执行
    # 调用stream（用流式获取每一个节点的处理情况：event事件【节点名字 节点处理后的状态】）
    final_state = None
    for event in graph_app.stream(init_state):
        for node_name, state in event.items():
            print(f"节点：{node_name}，状态：{state}")
            final_state = state

    return final_state


if __name__ == '__main__':

    setup_logging()



    import_file_path = r"D:\TTWork\Projects\AgentStudy\shopkeeper_brain\knowledge\processor\import_process\import_temp_dir\个人受理证明.pdf"
    file_dir = r"D:\TTWork\Projects\AgentStudy\shopkeeper_brain\knowledge\processor\import_process\output_temp_dir"
    final_state = run_import_graph(import_file_path = import_file_path, file_dir = file_dir)
    print(json.dumps(final_state, ensure_ascii=False, indent=2))

    # 打印图结构
    print("-" * 50)
    print("图结构：")
    graph_app.get_graph().print_ascii()