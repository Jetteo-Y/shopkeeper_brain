import os
from pathlib import Path
import re
from typing import Tuple, List
from urllib.parse import unquote

from knowledge.processor.import_process.base import BaseNode
from knowledge.processor.import_process.config import get_config
from knowledge.processor.import_process.exceptions import ValidationError, FileProcessingError
from knowledge.processor.import_process.state import ImportGraphState


class MarkDownImageNode(BaseNode):
    """
    处理markdown图片节点
    """
    name = "md_img_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:

        # 1.处理文件路径（1.1md内容 1.2md的path 1.3图片目录）
        md_content,md_path_obj,img_dir = self._get_img_md_content(state)
        if not img_dir.exists():
            self.logger.warning(f"文件{md_path_obj.name}不存在图片目录{img_dir}")
            state["md_content"] = md_content
            return state

        # 2.扫描处理markdown图片
        target_images_context = self._scan_and_filter_images(md_content,md_path_obj,img_dir)
        # 3.用VLM给图片生成图片描述(摘要）

        # 4.将图片上传到minio

        # 5.回写（将图片描述和图片地址）写到md_content中

        # 6.返回state
        # TODO: 处理markdown图片
        # print(f"处理markdown图片，状态：{state}")
        # return state
        return {"result": target_images_context}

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



if __name__ == '__main__':
    img_md_node = MarkDownImageNode()
    state = {
        "md_path" : r"D:\TTWork\Projects\AgentStudy\shopkeeper_brain\knowledge\processor\import_process\output_temp_dir\个人受理证明\hybrid_auto\个人受理证明.md"
    }
    result = img_md_node.process(state)

    print(result.get('result'))
