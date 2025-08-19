#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import sys
import time
import logging
import hashlib
from pathlib import Path
from typing import Optional, List, Dict
from dataclasses import dataclass, asdict
from datetime import datetime

import toml
import requests
from webdav3.client import Client as WebDAVClient
from gradio_client import Client as GradioClient, handle_file
from openai import OpenAI


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('asr_automation.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class Config:
    """配置类"""
    # Nextcloud 配置
    nextcloud_url: str
    nextcloud_username: str
    nextcloud_password: str
    nextcloud_folder: str
    
    # ASR 配置
    asr_url: str = "http://localhost:7860"
    asr_model: str = "large-v2"
    asr_language: str = "Automatic Detection"
    asr_file_format: str = "SRT"
    asr_initial_prompt: str = "以下是一段中文录音，可能包含少量英文单词。"  # 为中文内容优化的初始提示
    asr_prefix: str = "这是一段中文对话："  # 中文前缀，帮助更好识别中文语境
    
    # ChatAI 配置 (qwen3)
    chatai_api_key: str = ""
    chatai_base_url: str = ""
    chatai_model: str = "qwen-max"
    chatai_system_prompt: str = "你是一个专业的内容总结助手。请根据提供的音频转录内容，生成一个清晰、简洁的总结。总结应该包含主要观点、关键信息和重要结论。请用中文回答。"
    
    # 其他配置
    transcription_timeout: int = 3600
    supported_audio_formats: List[str] = None
    max_retries: int = 3
    

@dataclass
class FileRecord:
    """文件记录类"""
    filename: str
    file_size: int  # 文件大小（字节）
    modified_time: str  # 最后修改时间（ISO格式）
    transcribed: bool = False
    transcription_time: Optional[str] = None
    srt_path: Optional[str] = None
    error_message: Optional[str] = None

@dataclass
class ProgressRecord:
    """进度记录类"""
    last_update: str
    files: Dict[str, FileRecord]
    summary_generated: bool = False
    summary_time: Optional[str] = None
    summary_content: Optional[str] = None
    total_files: int = 0
    transcribed_files: int = 0


def load_config(config_file: str = "config.toml") -> Config:
    """加载配置文件"""
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            data = toml.load(f)
        
        return Config(
            nextcloud_url=data['nextcloud']['url'],
            nextcloud_username=data['nextcloud']['username'],
            nextcloud_password=data['nextcloud']['password'],
            nextcloud_folder=data['nextcloud']['folder'],
            asr_url=data.get('asr', {}).get('url', "https://asr.just.sudo-it.com/"),
            asr_model=data.get('asr', {}).get('model', "large-v2"),
            asr_language=data.get('asr', {}).get('language', "Automatic Detection"),
            asr_file_format=data.get('asr', {}).get('file_format', "SRT"),
            asr_initial_prompt=data.get('asr', {}).get('initial_prompt', "Hello!"),
            asr_prefix=data.get('asr', {}).get('prefix', ""),
            chatai_api_key=data.get('chatai', {}).get('api_key', ""),
            chatai_base_url=data.get('chatai', {}).get('base_url', ""),
            chatai_model=data.get('chatai', {}).get('model', "qwen-max"),
            chatai_system_prompt=data.get('chatai', {}).get('system_prompt', "总结"),
            transcription_timeout=data.get('general', {}).get('transcription_timeout', 3600),
            supported_audio_formats=data.get("general", {}).get("supported_audio_formats", []),
            max_retries=data.get('general', {}).get('max_retries', 3)
        )
    
    except FileNotFoundError:
        # 创建示例配置文件
        example_config = {
            'nextcloud': {
                'url': 'https://your-nextcloud.com/remote.php/dav/files/username/',
                'username': 'your_username',
                'password': 'your_password',
                'folder': '/path/to/audio/folder'
            },
            'asr': {
                'url': 'https://your-whisper-webui.com/',
                'model': 'large-v2',
                'language': 'Automatic Detection',
                'file_format': 'SRT',
                'initial_prompt': '以下是一段中文录音，可能包含少量英文单词。',
                'prefix': '这是一段中文对话：'
            },
            'chatai': {
                'api_key': 'your_openai_api_key',
                'base_url': 'https://your-openai-compatible-endpoint/',
                'model': 'qwen-max',
                "system_prompt": "你是一个专业的内容总结助手。请根据提供的音频转录内容，生成一个清晰、简洁的总结。总结应该包含主要观点、关键信息和重要结论。请用中文回答。"
            },
            'general': {
                "transcription_timeout": 3600,
                'supported_audio_formats': ['mp3', 'wav', 'm4a', "opus", "flac", "aac"],
                'max_retries': 3
            }
        }
        
        with open(config_file, 'w', encoding='utf-8') as f:
            toml.dump(example_config, f)
        
        logger.info(f"已创建示例配置文件: {config_file}")
        logger.info("请编辑配置文件后重新运行程序")
        sys.exit(1)

class NextcloudASRAutomation:
    """
    Nextcloud ASR 自动化类
    """
    def __init__(self, config: Config):
        self.config = config
        self.webdav_client = None
        self.asr_client = None
        self.chatai_client = None
        self.progress_file = "asr_progress.toml"
        self.progress: ProgressRecord = None
        
        self._setup_clients()
        self._load_progress()
    
    def _setup_clients(self):
        """设置各种客户端"""
        try:
            # 设置 WebDAV 客户端
            webdav_options = {
                'webdav_hostname': self.config.nextcloud_url,
                'webdav_login': self.config.nextcloud_username,
                'webdav_password': self.config.nextcloud_password,
                'webdav_timeout': 30
            }
            self.webdav_client = WebDAVClient(webdav_options)
            logger.info("WebDAV客户端连接成功")
            
            # 设置 ASR 客户端
            self.asr_client  = GradioClient(self.config.asr_url)
            logger.info("ASR客户端连接成功")

            # 设置 ChatAI 客户端
            if self.config.chatai_api_key:
                self.chatai_client = OpenAI(
                    api_key=self.config.chatai_api_key,
                    base_url=self.config.chatai_base_url
                )
                logger.info("ChatAI 客户端设置成功")

        except Exception as e:
            logger.error(f"客户端设置失败: {e}")
            raise

    def _load_progress(self):
        """加载进度文件"""
        progress_path = f"{self.config.nextcloud_folder}/{self.progress_file}"
        
        try:
            if self.webdav_client.check(progress_path):
                # 下载并解析进度文件
                temp_file = "/tmp/temp_progress.toml"
                # self.webdav_client.download_sync(progress_path, temp_file)
                self.download_large_file(progress_path, temp_file)
                
                with open(temp_file, 'r', encoding='utf-8') as f:
                    data = toml.load(f)
                
                # 转换为进度记录对象
                files_data = {}
                for filename, file_data in data.get('files', {}).items():
                    files_data[filename] = FileRecord(**file_data)
                
                self.progress = ProgressRecord(
                    last_update=data['last_update'],
                    files=files_data,
                    summary_generated=data.get('summary_generated', False),
                    summary_time=data.get('summary_time'),
                    summary_content=data.get('summary_content'),
                    total_files=data.get('total_files', 0),
                    transcribed_files=data.get('transcribed_files', 0)
                )
                
                os.remove(temp_file)
                logger.info("进度文件加载成功")
            else:
                # 创建新的进度记录
                self.progress = ProgressRecord(
                    last_update=datetime.now().isoformat(),
                    files={},
                    summary_generated=False,
                    summary_time=None,
                    summary_content=None,
                    total_files=0,
                    transcribed_files=0
                )
                logger.info("创建新的进度记录")
        except Exception as e:
            logger.error(f"加载进度文件失败: {e}")
            # 创建新的进度记录
            self.progress = ProgressRecord(
                last_update=datetime.now().isoformat(),
                files={},
                summary_generated=False,
                summary_time=None,
                summary_content=None,
                total_files=0,
                transcribed_files=0
            )
    def _save_progress(self):
        """保存进度文件"""
        try:
            # 转换为字典格式
            progress_dict = {
                'last_update': self.progress.last_update,
                'summary_generated': self.progress.summary_generated,
                'summary_time': self.progress.summary_time,
                'summary_content': self.progress.summary_content,
                'total_files': self.progress.total_files,
                'transcribed_files': self.progress.transcribed_files,
                'files': {}
            }
            
            for filename, file_record in self.progress.files.items():
                progress_dict['files'][filename] = asdict(file_record)
            
            # 保存到临时文件
            temp_file = "temp_progress.toml"
            with open(temp_file, 'w', encoding='utf-8') as f:
                toml.dump(progress_dict, f)
            
            # 上传到 Nextcloud
            progress_path = f"{self.config.nextcloud_folder}/{self.progress_file}"
            self.webdav_client.upload_sync(progress_path, temp_file)
            
            os.remove(temp_file)
            logger.info("进度文件保存成功")
            
        except Exception as e:
            logger.error(f"保存进度文件失败: {e}")
    
    def _get_file_metadata(self, file_path: str) -> tuple[int, str]:
        """获取文件元数据（大小和修改时间）"""
        try:
            file_info = self.webdav_client.info(file_path)
            
            # 获取文件大小
            file_size = file_info.get('size', 0) or file_info.get('content_length', 0)
            if isinstance(file_size, str):
                file_size = int(file_size)
            
            # 获取修改时间
            modified_time = file_info.get('modified', '') or file_info.get('last_modified', '')
            if isinstance(modified_time, str):
                # 确保时间格式统一
                try:
                    from datetime import datetime
                    # 尝试解析不同的时间格式
                    if 'T' in modified_time:
                        # ISO格式
                        dt = datetime.fromisoformat(modified_time.replace('Z', '+00:00'))
                    else:
                        # 尝试其他格式
                        dt = datetime.strptime(modified_time, '%a, %d %b %Y %H:%M:%S %Z')
                    modified_time = dt.isoformat()
                except:
                    # 如果解析失败，使用原字符串
                    pass
            
            logger.debug(f"文件元数据 {file_path}: 大小={file_size}, 修改时间={modified_time}")
            return file_size, modified_time
        except Exception as e:
            logger.error(f"获取文件元数据失败 {file_path}: {e}")
            return 0, ""
    
    def _scan_audio_files(self) -> Dict[str, tuple[int, str]]:
        """扫描音频文件并返回文件路径和元数据"""
        try:
            # 获取详细的文件列表信息
            file_list = self.webdav_client.list(self.config.nextcloud_folder, get_info=True)
            audio_files = {}

            path_split = self.config.nextcloud_folder + ("" if self.config.nextcloud_folder.endswith("/") else "/")

            for file_info in file_list:
                filename = file_info['path'].rsplit(path_split, 1)[-1]
                full_path = f"{path_split}{filename}"

                if file_info["isdir"]:
                    if not filename:
                        # 排除目录自己
                        continue
                    
                    logger.info(f"递归: {full_path}")
                    new_conf = asdict(self.config)
                    new_conf["nextcloud_folder"] = full_path
                    # 创建新实例
                    automation = NextcloudASRAutomation(Config(**new_conf))
                    automation.run()

                logger.info(f"检查文件: {full_path} -> {filename}")

                if any(filename.lower().endswith(ext) for ext in self.config.supported_audio_formats):
                    try:
                        # 从webdav列表信息中提取元数据
                        if isinstance(file_info, dict):
                            file_size = file_info.get('size', 0) or file_info.get('content_length', 0)
                            modified_time = file_info.get('modified', '') or file_info.get('last_modified', '')
                        else:
                            # 如果webdav list没有返回详细信息，单独获取
                            file_size, modified_time = self._get_file_metadata(full_path)
                        
                        # 确保数据类型正确
                        if isinstance(file_size, str):
                            file_size = int(file_size) if file_size.isdigit() else 0
                        
                        audio_files[full_path] = (file_size, modified_time)
                        
                    except Exception as e:
                        logger.warning(f"获取文件信息失败 {filename}: {e}")
                        # 使用默认值
                        audio_files[full_path] = (0, "")
            
            logger.info(f"发现 {len(audio_files)} 个音频文件")
            return audio_files
            
        except Exception as e:
            logger.error(f"扫描音频文件失败: {type(e)}: {e}")
            return {}

    def _detect_new_files(self, current_files: Dict[str, tuple[int, str]]) -> List[str]:
        """检测新文件或已修改的文件"""
        new_files = []
        
        for file_path, (file_size, modified_time) in current_files.items():
            filename = os.path.basename(file_path)
            
            if filename not in self.progress.files:
                # 完全新的文件
                new_files.append(file_path)
                logger.info(f"发现新文件: {filename}")
            else:
                # 检查文件是否被修改（比较文件大小和修改时间）
                existing_record = self.progress.files[filename]
                if (file_size != existing_record.file_size or 
                    modified_time != existing_record.modified_time):
                    new_files.append(file_path)
                    logger.info(f"检测到文件修改: {filename} (大小: {existing_record.file_size} -> {file_size}, 时间: {existing_record.modified_time} -> {modified_time})")
        
        return new_files
    def _monitor_transcription_progress(self, job, filename: str):
        """监控转录进度并显示进度信息"""
        start_time = time.time()
        last_log_time = start_time
        log_interval = 2
        
        try:
            while not job.done():
                current_time = time.time()
                elapsed_time = current_time - start_time
                
                # 获取任务状态
                try:
                    status = job.status()
                    
                    # 每隔一定时间记录进度
                    if current_time - last_log_time >= log_interval:
                        if hasattr(status, 'progress') and status.progress:
                            # 如果有具体进度信息
                            try:
                                if isinstance(status.progress, (list, tuple)) and len(status.progress) >= 2:
                                    current_step = status.progress[0]
                                    total_steps = status.progress[1]
                                    progress_percent = (current_step / total_steps) * 100 if total_steps > 0 else 0
                                    logger.info(f"转录进度 [{filename}]: {progress_percent:.1f}% ({current_step}/{total_steps}) - 已用时 {elapsed_time:.0f}秒")
                                else:
                                    logger.info(f"转录进行中 [{filename}]: {status.progress} - 已用时 {elapsed_time:.0f}秒")
                            except:
                                logger.info(f"转录进行中 [{filename}]: 进度信息解析失败 - 已用时 {elapsed_time:.0f}秒")
                        else:
                            # 没有具体进度，显示简单状态
                            status_text = getattr(status, 'status', 'PROCESSING')
                            logger.info(f"转录状态 [{filename}]: {status_text} - 已用时 {elapsed_time:.0f}秒")
                        
                        last_log_time = current_time
                
                except Exception as status_error:
                    # 如果获取状态失败，显示基本信息
                    if current_time - last_log_time >= log_interval:
                        logger.info(f"转录进行中 [{filename}]: 状态查询失败 - 已用时 {elapsed_time:.0f}秒")
                        last_log_time = current_time

                # 检查超时
                if elapsed_time > self.config.transcription_timeout:
                    logger.warning(f"转录任务超时 [{filename}]: 已运行 {elapsed_time:.0f}秒")
                    try:
                        job.cancel()
                    except:
                        pass
                    raise Exception("转录任务超时")
                
                time.sleep(2)  # 每2秒检查一次状态
            
            # 任务完成，获取结果
            result = job.result()
            total_time = time.time() - start_time
            logger.info(f"转录完成 [{filename}]: 总用时 {total_time:.1f}秒")
            
            return result
            
        except Exception as e:
            logger.error(f"转录进度监控失败 [{filename}]: {e}")
            # 尝试获取结果，即使监控失败
            try:
                if job.done():
                    return job.result()
                else:
                    # 如果任务还在运行，尝试等待一段时间
                    logger.info(f"监控失败，等待任务完成 [{filename}]...")
                    return job.result()  # 这会阻塞直到完成
            except Exception as result_error:
                logger.error(f"获取转录结果失败 [{filename}]: {result_error}")
                return None
        finally:
            job.cancel()

    def download_large_file(self, file_path, local_file, chunk_size=8192):
        """
        使用 requests 下载
        """
        url = ((self.config.nextcloud_url[:-1] if self.config.nextcloud_url.endswith("/") else self.config.nextcloud_url) +
               file_path)
        auth = (self.config.nextcloud_username, self.config.nextcloud_password)
        with requests.get(url, auth=auth, stream=True) as response:
            response.raise_for_status()
            with open(local_file, 'wb') as f:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    f.write(chunk)

    def _transcribe_audio(self, file_path: str) -> Optional[str]:
        """转录音频文件"""
        filename = os.path.basename(file_path)
        
        try:
            # 下载文件到本地
            local_file = f"/tmp/temp_{filename}"
            logger.info(f"开始下载: {file_path} -> {local_file}")
            self.download_large_file(file_path, local_file)
            
            logger.info(f"开始转录: {filename}")
            
            # 调用 ASR API
            job = self.asr_client.submit(
                files=[handle_file(local_file)],
                input_folder_path="",
                include_subdirectory=False,
                save_same_dir=True,
                file_format=self.config.asr_file_format,
                add_timestamp=False,
                progress=self.config.asr_model,
                param_7=self.config.asr_language,
                param_8=False,  # 不翻译为英语
                param_9=5,      # beam_size
                param_10=-1,    # log_prob_threshold
                param_11=0.6,   # no_speech_threshold
                param_12="float32",  # compute_type
                param_13=5,     # best_of
                param_14=1,     # patience
                param_15=True,  # condition_on_previous_text
                param_16=0.5,   # prompt_reset_on_temperature
                param_17=self.config.asr_initial_prompt,  # 中文优化的初始提示
                param_18=0,     # temperature
                param_19=2.4,   # compression_ratio_threshold
                param_20=1,     # length_penalty
                param_21=1,     # repetition_penalty
                param_22=0,     # no_repeat_ngram_size
                param_23=self.config.asr_prefix,  # 中文前缀，优化识别效果
                param_24=True,  # suppress_blank
                param_25="[-1]", # suppress_tokens
                param_26=1,     # max_initial_timestamp
                param_27=False, # word_timestamps
                param_28="\"'“¿([{-",  # From YAML: prepend_punctuations
                param_29="\"'.。,，!！?？:：”)]}、",  # From YAML: append_punctuations
                param_30=None,  # From YAML: max_new_tokens: null
                param_31=30,    # From YAML: chunk_length: 30
                param_32=None,  # From YAML: hallucination_silence_threshold: null
                param_33=None,  # From YAML: hotwords: null (using None instead of empty string)
                param_34=0.5,   # language_detection_threshold
                param_35=1,     # language_detection_segments
                param_36=24,    # batch_size
                param_37=True,  # offload_sub_model
                param_38=True, # enable_silero_vad
                param_39=0.5,   # speech_threshold
                param_40=250,   # min_speech_duration
                param_41=9999,  # max_speech_duration
                param_42=1000,  # min_silence_duration
                param_43=2000,  # speech_padding
                param_44=False, # enable_diarization
                param_45="cuda", # device
                param_46="",    # hf_token
                param_47=True,  # offload_sub_model_2
                param_48=False, # enable_bgm_remover
                param_49="UVR-MDX-NET-Inst_HQ_4", # bgm_model
                param_50="cuda", # bgm_device
                param_51=256,   # segment_size
                param_52=False, # save_separated_files
                param_53=True,  # offload_bgm_model
                api_name="/transcribe_file"
            )
            logger.info(f"任务已提交，开始监控转录进度: {filename}")
            result = self._monitor_transcription_progress(job, filename)
            
            # 清理本地文件
            os.remove(local_file)
            
            if result and len(result) >= 2 and result[1]:
                # 获取生成的字幕文件
                srt_files = result[1]
                if srt_files:
                    # 上传字幕文件到 Nextcloud
                    srt_filename = f"{Path(filename).stem}.srt"
                    srt_path = str(Path(self.config.nextcloud_folder) / Path(srt_filename))
                    
                    self.webdav_client.upload_sync(srt_path, srt_files[0])
                    logger.info(f"转录完成，字幕文件已上传: {srt_filename}")
                    
                    # 清理本地字幕文件
                    if os.path.exists(srt_files[0]):
                        os.remove(srt_files[0])
                    
                    return srt_path
            
            logger.warning(f"转录结果为空: {filename}")
            return None
            
        except Exception as e:
            logger.error(f"转录失败 {filename}: {repr(e)}")
            # 清理本地文件
            if os.path.exists(local_file):
                os.remove(local_file)
            return None

    
    def _generate_summary(self) -> Optional[str]:
        """生成总结"""
        if not self.chatai_client:
            logger.warning("ChatAI 客户端未配置，跳过总结生成")
            return None
        
        try:
            # 收集所有字幕内容
            all_transcriptions = []
            
            for filename, file_record in self.progress.files.items():
                if file_record.transcribed and file_record.srt_path:
                    try:
                        # 下载字幕文件
                        temp_srt = f"temp_{Path(filename).stem}.srt"
                        self.download_large_file(file_record.srt_path, temp_srt)
                        
                        
                        with open(temp_srt, 'r', encoding='utf-8') as f:
                            content = f.read()
                            all_transcriptions.append(f"=== {filename} ===\n{content}\n")
                        
                        os.remove(temp_srt)
                        
                    except Exception as e:
                        logger.error(f"读取字幕文件失败 {file_record.srt_path}: {e}")
            
            if not all_transcriptions:
                logger.warning("没有可用的转录内容，无法生成总结")
                return None
            
            # 组合所有转录内容
            combined_content = "\n".join(all_transcriptions)
            
            # 生成总结
            logger.info("开始生成总结...")
            
            response = self.chatai_client.chat.completions.create(
                model=self.config.chatai_model,
                messages=[
                    {
                        "role": "system",
                        "content": self.config.chatai_system_prompt
                    },
                    {
                        "role": "user",
                        "content": f"请对以下音频转录内容进行总结：```{combined_content}```"
                    }
                ],
                temperature=0.7,
                max_tokens=2000
            )
            
            summary = response.choices[0].message.content
            
            # 保存总结到文件
            summary_filename = f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            summary_path = f"{self.config.nextcloud_folder}/{summary_filename}"
            
            temp_summary = "temp_summary.md"
            with open(temp_summary, 'w', encoding='utf-8') as f:
                f.write(f"# 音频内容总结\n\n")
                f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write(f"总结内容:\n\n{summary}\n\n")
                f.write(f"## 原始文件列表\n\n")
                for filename in self.progress.files.keys():
                    f.write(f"- {filename}\n")
            
            self.webdav_client.upload_sync(summary_path, temp_summary)
            os.remove(temp_summary)
            
            logger.info(f"总结生成完成: {summary_filename}")
            return summary
            
        except Exception as e:
            logger.error(f"生成总结失败: {e}")
            return None
    
    def run(self):
        """运行主程序"""
        logger.info("开始运行 Nextcloud ASR 自动化脚本")
        
        try:
            # 扫描音频文件
            current_files = self._scan_audio_files()
            if not current_files:
                logger.info("未发现音频文件")
                return
            
            # 检测新文件或修改的文件
            new_files = self._detect_new_files(current_files)
            
            if not new_files:
                logger.info("没有新文件需要处理")
                # 检查是否需要重新生成总结
                if self.progress.transcribed_files > 0 and not self.progress.summary_generated:
                    logger.info("检测到已转录文件但未生成总结，开始生成总结...")
                    summary = self._generate_summary()
                    if summary:
                        self.progress.summary_generated = True
                        self.progress.summary_time = datetime.now().isoformat()
                        self.progress.summary_content = summary
                        self.progress.last_update = datetime.now().isoformat()
                        self._save_progress()
                return
            
            logger.info(f"发现 {len(new_files)} 个需要处理的文件")
            
            # 处理新文件
            for file_path in new_files:
                filename = os.path.basename(file_path)
                
                # 获取文件元数据
                file_size, modified_time = current_files[file_path]
                
                # 创建或更新文件记录
                file_record = FileRecord(
                    filename=filename,
                    file_size=file_size,
                    modified_time=modified_time,
                    transcribed=False,
                    transcription_time=None,
                    srt_path=None,
                    error_message=None
                )
                
                # 尝试转录
                for attempt in range(self.config.max_retries):
                    try:
                        srt_path = self._transcribe_audio(file_path)
                        if srt_path:
                            file_record.transcribed = True
                            file_record.transcription_time = datetime.now().isoformat()
                            file_record.srt_path = srt_path
                            file_record.error_message = None
                            logger.info(f"文件转录成功: {filename}")
                            break
                        else:
                            raise Exception("转录返回空结果")
                    
                    except Exception as e:
                        error_msg = f"转录失败 (尝试 {attempt + 1}/{self.config.max_retries}): {e}"
                        logger.error(error_msg)
                        file_record.error_message = error_msg
                        
                        if attempt < self.config.max_retries - 1:
                            time.sleep(5)  # 等待5秒后重试
                
                # 更新进度
                self.progress.files[filename] = file_record
                if file_record.transcribed:
                    self.progress.transcribed_files = sum(1 for f in self.progress.files.values() if f.transcribed)
                
                self.progress.total_files = len(self.progress.files)
                self.progress.last_update = datetime.now().isoformat()
                
                # 重置总结状态（因为有新文件）
                if new_files:
                    self.progress.summary_generated = False
                    self.progress.summary_time = None
                
                self._save_progress()
            
            # 如果所有文件都转录完成，生成总结
            if self.progress.transcribed_files > 0 and not self.progress.summary_generated:
                logger.info("所有文件转录完成，开始生成总结...")
                summary = self._generate_summary()
                if summary:
                    self.progress.summary_generated = True
                    self.progress.summary_time = datetime.now().isoformat()
                    self.progress.summary_content = summary
                    self.progress.last_update = datetime.now().isoformat()
                    self._save_progress()
            
            logger.info(f"处理完成。总文件数: {self.progress.total_files}, 已转录: {self.progress.transcribed_files}")
            
        except Exception as e:
            logger.error(f"运行过程中发生错误: {e}")
            raise
    
def main(config_file = "config.toml"):
    try:
        # 加载配置
        config = load_config(config_file)
        
        # 创建自动化实例
        automation = NextcloudASRAutomation(config)
        
        # 运行
        automation.run()
        
    except KeyboardInterrupt:
        logger.info("程序被用户中断")
    except Exception as e:
        logger.error(f"程序运行失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Nextcloud ASR Automation")
    parser.add_argument("-c", "--config", default="config/config.toml", help="Path to the configuration file")
    args = parser.parse_args()

    while 1:
        main(args.config)
        time.sleep(60)