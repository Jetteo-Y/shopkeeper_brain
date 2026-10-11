import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Tuple

from knowledge.processor.import_process.base import BaseNode, setup_logging
from knowledge.processor.import_process.exceptions import ValidationError, FileProcessingError, PdfConversionError
from knowledge.processor.import_process.state import ImportGraphState


class PdfToMdNode(BaseNode):
    """Node for converting PDF to Markdown"""
    name = "pdf_to_md_node"


    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 1.对参数校验
        import_file_path_obj,file_dir_obj = self._validate_state_inputs_path(state)

        # 2.利用MinerU工具解析pdf成为md
        processed_code = self._execute_mineru(import_file_path_obj,file_dir_obj)
        if processed_code != 0:
            raise PdfConversionError("MinerU解析PDF执行失败",self.name)

        # 3.获取md的path
        md_path = self._get_md_path(import_file_path_obj, file_dir_obj)

        # 4.更新state字典的md_path
        state['md_path'] = md_path

        # 5.返回state
        return state


    def _validate_state_inputs_path(self, state: ImportGraphState) -> Tuple[Path,Path]:
        self.log_step("step1","校验输入参数")

        # 1.获取输入pdf文件路径
        import_file_path = state.get('import_file_path','')

        # 2.获取解析后的输出路径
        file_dir = state.get('file_dir','')

        # 3.校验输入的文件路径
        if not import_file_path:
            raise ValidationError("输入的文件路径不能为空",self.name)

        # 4.用Path标准化
        import_file_path_obj = Path(import_file_path)

        # 5.校验文件是否存在
        if not import_file_path_obj.exists():
            raise FileProcessingError("输入的文件路径不存在",self.name)

        # 6.判断输出目录是否为空
        if not file_dir:
        #     默认目录做兜底
            file_dir = import_file_path_obj.parent

        # 7.用Path标准化
        file_dir_obj = Path(file_dir)
        self.logger.info(f"上传文件的路径为{import_file_path_obj}")
        self.logger.info(f"输出目录为{file_dir_obj}")

        # 8.返回 输出文件 以及输出目录的标准path
        return import_file_path_obj,file_dir_obj

    def _execute_mineru(self,import_file_path_obj:Path,file_dir_obj:Path):

        self.log_step("step2","执行MinerU工具")

        # 当前虚拟环境目录，例如：
        # D:\TTWork\Projects\AgentStudy\shopkeeper_brain\knowledge\.venv
        venv_dir = Path(sys.prefix)
        # CUDA_PATH 指向 .venv\Lib
        cuda_path = venv_dir / "Lib"
        # lmdeploy 要求 CUDA_PATH 下存在 bin
        (cuda_path / "bin").mkdir(parents=True, exist_ok=True)
        # 复制当前环境变量
        env = os.environ.copy()
        # 显式设置 CUDA_PATH
        env["CUDA_PATH"] = str(cuda_path)
        self.logger.info(f"CUDA_PATH={env['CUDA_PATH']}")



        # 1.构建命令行
        cmd = [
            "mineru",
            "-p",
            str(import_file_path_obj), # 输入文件路径
            "-o",
            str(file_dir_obj), # 输出目录\
            "--source",
            "local"
        ]

        process_start_time = time.time()
        # 2.执行命令行(子进程执行命令行) 自动读取到主教程的环境变量
        proc = subprocess.Popen(
            args=cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            errors='replace',
            text=True,
            encoding='utf-8',
            bufsize=1,
            env=env
        )

        # 3.读取子进程的输出
        for line in proc.stdout:
            self.logger.info(f"执行MinerU产生的日志：{line}")

        # 4.等待子进程结束
        processed_code = proc.wait()

        process_end_time = time.time()
        if processed_code == 0:
            self.logger.info(f"MinerU执行成功解析文件：{import_file_path_obj} 耗时：{process_end_time-process_start_time:.2f}秒")
        else:
            self.logger.error(f"MinerU执行失败解析文件：{import_file_path_obj}")

        # 5.返回
        return processed_code

    def _get_md_path(self,import_file_path_obj:Path, file_dir_obj:Path):
        file_name = import_file_path_obj.stem
        md_path = file_dir_obj / file_name / "hybrid_auto" / f"{file_name}.md"
        return str(md_path)

        pass



if __name__ == '__main__':
    setup_logging()
    pdf_to_md_node = PdfToMdNode()

    pdf_to_md_node_init_state = {
        "import_file_path": r"D:\TTWork\Projects\AgentStudy\shopkeeper_brain\knowledge\processor\import_process\import_temp_dir\个人受理证明.pdf",
        "file_dir": r"D:\TTWork\Projects\AgentStudy\shopkeeper_brain\knowledge\processor\import_process\output_temp_dir"
    }

    result = pdf_to_md_node.process(ImportGraphState(pdf_to_md_node_init_state))

    print(json.dumps(result,indent=4, ensure_ascii=False))


