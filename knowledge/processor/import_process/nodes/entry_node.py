import json
from pathlib import Path

from knowledge.processor.import_process.base import BaseNode
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.processor.import_process.exceptions import ValidationError



class EntryNode(BaseNode):
    """
	实体节点
	位置：整个导入流程中的位置（第一位）
	作用：对上传的文件类型做判断（.pdf文件 or .md文件）
    """
    name = "entry"

    def process(self,state:ImportGraphState) ->ImportGraphState:
        """
        处理文件类型的检测
	    Args
		    state：ImportGraphState 该节点处理之前的节点状态
	    Return：ImportGraphState：该节点处理之后的节点状态
	    """
        # 1.获取导入的文件路径以及文件所在的目录
        self.log_step("Step1","【获取文件路径】")
        import_file_path = state.get("import_file_path")
        file_dir = state.get("file_dir")

        # 2.简单校验一下 文件路径以及所在目录
        self.log_step("Step2","【检测文件路径】")
        if not import_file_path or not file_dir:
            raise ValidationError("文件目录或者文件不存在",self.name)

        # 3.使用标准的Path对象操作文件逻辑
        path = Path(import_file_path)

        # 4.获取上传文件的后缀
        self.log_step("Step3","【获取文件后缀】")
        suffix = path.suffix

        # 5.判断文件的后缀
        if suffix == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = import_file_path
        elif suffix == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = import_file_path

        else:
            self.logger.debug(f"不支持的文件类型:{suffix}")
            raise ValidationError(f"不支持的文件类型:{suffix}")

        # 6.获取文件的标题名
        state["file_title"] = path.stem

        # 7.返回state
        return state


if __name__ == '__main__':
    pdf_path = r"D:\TTWork\Projects\AgentStudy\shopkeeper_brain\knowledge\processor\import_process\import_temp_dir\个人受理证明.pdf"

    test_entry_state = {
        "import_file_path":pdf_path,
        "file_dir":pdf_path
    }

    entry_node = EntryNode()

    process_state = entry_node.process(test_entry_state)

    print(process_state)

    print("--------------------------------------------")

    print(json.dumps(process_state,ensure_ascii=False,indent=4))