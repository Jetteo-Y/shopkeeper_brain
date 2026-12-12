import base64
import logging
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Tuple, List, Deque
from urllib.parse import unquote

from langchain_openai import OpenAI
from openai import OpenAI

from knowledge.processor.import_process.base import BaseNode, setup_logging
from knowledge.processor.import_process.config import get_config
from knowledge.processor.import_process.exceptions import ValidationError, FileProcessingError
from knowledge.processor.import_process.state import ImportGraphState


class MarkDownImageNode(BaseNode):
    """
    处理markdown图片节点
    """
    name = "md_img_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:

        config = get_config()

        # 1.处理文件路径（1.1md内容 1.2md的path 1.3图片目录）
        md_content,md_path_obj,img_dir = self._get_img_md_content(state)
        if not img_dir.exists():
            self.logger.warning(f"文件{md_path_obj.name}不存在图片目录{img_dir}")
            state["md_content"] = md_content
            return state

        # 2.扫描处理markdown图片
        target_images_context = self._scan_and_filter_images(md_content,md_path_obj,img_dir)
        # 3.用VLM给图片生成图片描述(摘要）
        images_summaries = self._extract_img_summary(md_path_obj.stem, target_images_context, config)

        # 4.将图片上传到minio

        # 5.回写（将图片描述和图片地址）写到md_content中

        # 6.返回state
        # TODO: 处理markdown图片
        # print(f"处理markdown图片，状态：{state}")
        # return state
        return {"img_context": target_images_context,"images_summaries": images_summaries}

    def _get_img_md_content(self, state: ImportGraphState) -> Tuple[str, Path, Path]:
        """
        获取markdown图片内容
        :param state:
        :return:
        """
        # 1.获取md_patn
        md_path = state.get('md_path','')

        if not md_path:
            raise ValidationError("md文件不存在", self.name)

        md_path_obj = Path(md_path)

        if not md_path_obj.exists():
            raise FileProcessingError("md文件路径无效", self.name)

        with open(md_path_obj,"r",encoding="utf-8") as f:
            md_content = f.read()

        # 2.获取图片目录
        img_dir = md_path_obj.parent / "images"

        return md_content,md_path_obj,img_dir

    def _scan_and_filter_images_ai(self, md_content: str, md_path_obj: Path, img_dir: Path):
        """
        扫描处理markdown图片
        扫描并处理图片
        返回所有有效图片的丰富信息(image_name，image_path，图片的上下文)
        图片上下文 上文图片 下文 找上文和下文的策略通过max_char_number(max_total)丢失语义混合策略(max_total)
        最终获取上下文的策略是:
        1.先找到当前图片的最近一个标题(定位到标题的位置以及标题的内容)
        2.从图片内容的上一行开始向上找 一直找到最近的这个标题下一行
        3.根据开始索引和结束索引定位到两个索引间的内容
        4.利用段落和最大字符数选择从这个区域中最终留下多少
        5.下文同理

        :param md_content:
        :param md_path_obj:
        :param img_dir:
        :return:
        """





        max_char_number = 500
        max_total = 1000
        lines = md_content.splitlines()
        heading_pattern = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
        image_pattern = re.compile(r"!\[([^\]]*)\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+[^)]*)?\)")
        image_lines = {i for i, line in enumerate(lines) if image_pattern.search(line)}
        headings = [(i, match.group(1)) for i, line in enumerate(lines)
                    if (match := heading_pattern.match(line))]
        root = img_dir.resolve()

        def nearby_context(start: int, stop: int, *, reverse: bool) -> str:
            """按距离挑选段落，超过长度时只截取最邻近的部分。"""
            paragraphs = []
            current = []
            indices = range(stop - 1, start - 1, -1) if reverse else range(start, stop)
            for index in indices:
                line = image_pattern.sub("", lines[index]).strip()
                if not line or index in image_lines:
                    if current:
                        paragraphs.append("\n".join(reversed(current) if reverse else current))
                        current = []
                else:
                    current.append(line)
            if current:
                paragraphs.append("\n".join(reversed(current) if reverse else current))

            selected = []
            remaining = max_char_number
            for paragraph in paragraphs:
                separator = 2 if selected else 0
                if remaining <= separator:
                    break
                available = remaining - separator
                if len(paragraph) > available:
                    paragraph = paragraph[-available:] if reverse else paragraph[:available]
                selected.append(paragraph)
                remaining -= len(paragraph) + separator
            if reverse:
                selected.reverse()
            return "\n\n".join(selected)

        images = []
        for line_index, line in enumerate(lines):
            for match in image_pattern.finditer(line):
                reference = unquote(match.group(2) or match.group(3))
                # 仅处理当前 Markdown 对应图片目录中的本地文件。
                if reference.startswith(("/", "\\")) or re.match(r"^[a-zA-Z][\w+.-]*:", reference):
                    continue
                image_path = (md_path_obj.parent / Path(reference.replace("\\", "/"))).resolve()
                if not image_path.is_relative_to(root) or not image_path.is_file():
                    continue

                previous = [(i, title) for i, title in headings if i < line_index]
                heading_index, heading = previous[-1] if previous else (-1, "")
                next_heading = next((i for i, _ in headings if i > line_index), len(lines))
                previous_image = max((i for i in image_lines if heading_index < i < line_index), default=heading_index)
                next_image = min((i for i in image_lines if line_index < i < next_heading), default=next_heading)
                before = nearby_context(previous_image + 1, line_index, reverse=True)
                after = nearby_context(line_index + 1, next_image, reverse=False)
                # 两侧各自有上限，同时约束合计长度。
                if len(before) + len(after) > max_total:
                    after = after[:max_total - len(before)]
                images.append({
                    "image_name": image_path.name,
                    "image_path": image_path,
                    "heading": heading,
                    "context_before": before,
                    "context_after": after,
                    "context": "\n\n".join(part for part in (heading, before, after) if part),
                })
        return images


    # 视频教学方法------------------------------------------------------------------------------------------------
    def _scan_and_filter_images(self, md_content: str, md_path_obj: Path, image_dir: str)-> List[
        Tuple[str,str,Tuple[str, str, str]]]:


        self.log_step("Step2",f"扫描图片文件目录{image_dir}")

        config = get_config()

        target_images_context = []
        # 1.遍历图片文件目录
        for file_name in os.listdir(image_dir):
            file_ext = os.path.splitext(file_name)[1]
            if file_ext.lower() not in config.image_extensions:
                continue

            img_path = str(image_dir / file_name)

            img_context = self._find_img_context_with_limit(md_content, file_name, config.img_max_content_length)

            if not img_context:
                self.logger.warning(f"未在 Markdown 中匹配到图片引用，跳过：{file_name}")
                continue
            primary_img_context = img_context[0]

            target_images_context.append((file_name, img_path, primary_img_context))

        self.logger.info(f"扫描图片文件目录完成，共找到{len(target_images_context)}张图片")
        return target_images_context


    def _find_img_context_with_limit(self, md_content: str, img_name: str, max_chars=200) -> List[Tuple[str, str, str]]:
#         1.定义正则的规则
        re_pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(img_name) + r".*?\)")

        imgs_context = []

        # 2.遍历每一行 查看是否满足图片的正则规则
        md_lines = md_content.split("\n")
        for line_idx, line in enumerate(md_lines):
            if not re_pattern.match(line):
                continue

            # 找到了 定位这张图片最近的标题，提取上文内容
            head_title = ""
            head_index = -1
            for i in range(line_idx - 1, -1, -1):
                if re.match(r"^#{1,6}\s+", md_lines[i]):
                    head_title = md_lines[i]
                    head_index = i
                    break
            pre_content_start_index = head_index + 1
            pre_content = md_lines[pre_content_start_index:line_idx]
            img_pre_context = self._extract_img_context_with_limit(pre_content, max_chars, direction= "front")

            # 找到这张图片最近的标题，提取下文内容
            next_title = ""
            next_index = len(md_lines)
            for i in range(line_idx + 1, next_index):
                if re.match(r"^#{1,6}\s+", md_lines[i]):
                    next_title = md_lines[i]
                    next_index = i
                    break
            next_content_start_index = line_idx + 1
            next_content = md_lines[next_content_start_index:next_index]
            img_next_context = self._extract_img_context_with_limit(next_content, max_chars, direction= "back")

            imgs_context.append((head_title, img_pre_context, img_next_context))

        return imgs_context

    def _extract_img_context_with_limit(self, lines: list[str], max_chars: int, direction: str) -> str:
        current_paragraph = []
        final_paragraph = []

        for line in lines:
            clen_strip = line.strip()
            if not clen_strip:
                if current_paragraph:
                    final_paragraph.append("\n".join(current_paragraph))
                    current_paragraph = []
            else:
                if re.match(r"^!\[.*?\]\(.*?\)$", clen_strip):
                    if current_paragraph:
                        final_paragraph.append("\n".join(current_paragraph))
                        current_paragraph = []
                    continue
                current_paragraph.append(line)

        if current_paragraph:
            final_paragraph.append("\n".join(current_paragraph))


        if direction == "front":
            final_paragraph.reverse()


        # 判断长度
        total = 0
        selected = []
        for paragraph in final_paragraph:
            para_len = len(paragraph)

            if total + para_len > max_chars and selected:
                break
            selected.append(paragraph)
            total += para_len

        if direction == "front":
            selected.reverse()
        return "\n\n".join(selected)


    def _extract_img_summary(self , document_title : str, target_img_context: List[Tuple[str,str,Tuple[str, str, str]]], config):
        self.log_step("step3", "提取图片摘要")

        summaries = {}
        request_timestamps: Deque[float] = deque()
        try:
            client = OpenAI(
                api_key=config.openai_api_key,
                base_url=config.openai_api_base
            )
        except Exception as e:
            logging.error(f"初始化 OpenAI 客户端失败: {e}")
            return summaries

        for img_name, img_path, img_context in target_img_context:
            # 限流
            # self._enforce_rate_limit(request_timestamps, config.requests_per_minute, 60)


            summary = self._extract_img_summary_with_openai(client, img_name, img_path, img_context, document_title, config)
            summaries[img_name] = summary

        logging.info(f"提取图片摘要完成，共提取{len(summaries)}张图片的摘要")
        return summaries

    def _enforce_rate_limit(
            self,
            request_timestamps: Deque[float],
            max_requests: int,
            window_seconds: int = 60
    ):
        """
        强制执行 API 请求速率限制。

        Args:
            request_timestamps (Deque[float]): 请求时间戳队列。
            max_requests (int): 窗口内最大请求数。
            window_seconds (int, optional): 时间窗口大小（秒）。
        """
        current_time = time.time()

        # 移除窗口外的时间戳
        while request_timestamps and current_time - request_timestamps[0] >= window_seconds:
            request_timestamps.popleft()

        # 达到上限则等待
        if len(request_timestamps) >= max_requests:
            sleep_duration = window_seconds - (current_time - request_timestamps[0])
            if sleep_duration > 0:
                self.logger.info(f"达到速率限制，暂停 {sleep_duration:.2f} 秒...")
                time.sleep(sleep_duration)

            current_time = time.time()
            while request_timestamps and current_time - request_timestamps[0] >= window_seconds:
                request_timestamps.popleft()

        request_timestamps.append(current_time)



    def _extract_img_summary_with_openai(self, client, img_name, img_path, img_context, document_title, config) -> str:
        section_title, pre_context, next_context = img_context

        context_parts = []
        if section_title:
            context_parts.append(section_title)
        if pre_context:
            context_parts.append(pre_context)
        if next_context:
            context_parts.append(next_context)

        final_context = "\n".join(context_parts) if context_parts else "暂无可用上下文"

        image_data = ""
        try:
            with open(img_path, "rb") as f:
                image_data = base64.b64encode(f.read()).decode("utf-8")
        except Exception as e:
            return "图片读取失败"



        # 5. 调用 VLM
        try:
            response = client.chat.completions.create(
                model=config.vl_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "任务：为 Markdown 文档中的图片生成一个简短的中文标题。\n"
                                    "背景信息：\n"
                                    f'1. 所属文档标题："{document_title}"\n'
                                    f"2. 图片上下文：{final_context}\n"
                                    "请结合图片视觉内容和上述上下文信息，用中文简要总结这张图片的内容，"
                                    '生成一个精准的中文标题（不要包含"图片"二字）。'
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_data}"
                                },
                            },
                        ],
                    },
                ],
            )
            summary = response.choices[0].message.content.strip().replace("\n", " ")
            return summary
        except Exception as e:
            self.logger.warning(f"图片摘要生成失败 {img_path}: {e}")
            return "图片描述"


if __name__ == '__main__':
    setup_logging()
    img_md_node = MarkDownImageNode()
    state = {
        "md_path" : r"D:\TTWork\Projects\AgentStudy\shopkeeper_brain\knowledge\processor\import_process\output_temp_dir\个人受理证明\hybrid_auto\个人受理证明.md"
    }
    result = img_md_node.process(state)

    print(result.get('images_summaries'))
