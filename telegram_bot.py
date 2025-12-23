import asyncio
import logging
import re

from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram import F
from html import unescape
import requests
import uuid
import os
import tempfile
import numpy as np
import scipy.io.wavfile
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_gigachat.chat_models import GigaChat
import warnings
import urllib3

# --- Подавление предупреждений ---
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain_core")

# --- Загрузка токенов ---
try:
    with open('authspeech.txt', 'r', encoding='utf-8') as f:
        GIGACHAT_AUTH_KEY = f.read().strip()
    with open('authgiga.txt', 'r', encoding='utf-8') as f:
        GIGA_AUTH_KEY = f.read().strip()
    with open('telegram_token.txt', 'r', encoding='utf-8') as f:
        TELEGRAM_BOT_TOKEN = f.read().strip()
except FileNotFoundError:
    print("Файлы с токенами 'authspeech.txt', 'authgiga.txt' или 'telegram_token.txt' не найдены.")
    exit(1)

# --- Конфигурация URL ---
AUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
SALUTE_SPEECH_TOKEN_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
SALUTE_SPEECH_STT_URL = "https://smartspeech.sber.ru/rest/v1/speech:recognize"
SALUTE_SPEECH_TTS_URL = "https://smartspeech.sber.ru/rest/v1/text:synthesize"

# --- Кэширование токенов ---
_cached_giga_access_token = None
_cached_salute_access_token = None

def _get_giga_access_token() -> str:
    global _cached_giga_access_token
    if _cached_giga_access_token:
        return _cached_giga_access_token

    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Authorization": f"Basic {GIGA_AUTH_KEY}",
        "RqUID": str(uuid.uuid4())
    }

    data = {"scope": "GIGACHAT_API_PERS"}

    resp = requests.post(AUTH_URL, headers=headers, data=data, verify=False)
    resp.raise_for_status()

    token = resp.json().get("access_token")
    if not token:
        raise RuntimeError(f"Не удалось получить токен GigaChat: {resp.text}")

    _cached_giga_access_token = token
    return token

def get_salute_speech_token(auth_key: str) -> str:
    global _cached_salute_access_token
    if _cached_salute_access_token:
        return _cached_salute_access_token

    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Authorization": f"Basic {auth_key}",
        "RqUID": str(uuid.uuid4())
    }

    data = {"scope": "SALUTE_SPEECH_PERS"}

    resp = requests.post(SALUTE_SPEECH_TOKEN_URL, headers=headers, data=data, verify=False)
    resp.raise_for_status()

    token = resp.json().get("access_token")
    if not token:
        raise RuntimeError(f"Не удалось получить токен SaluteSpeech: {resp.text}")

    _cached_salute_access_token = token
    return token

def stt(file_path, token):
    """Speech-to-Text: Распознавание речи."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "audio/x-pcm;bit=16;rate=16000" # Предполагаем, что аудио будет в нужном формате
    }

    with open(file_path, "rb") as audio_file:
        audio_data = audio_file.read()

    response = requests.post(SALUTE_SPEECH_STT_URL, headers=headers, data=audio_data, verify=False)

    if response.status_code == 200:
        result = response.json()
        return result.get("result", [""])[0]
    else:
        print(f"Ошибка STT: {response.status_code} - {response.text}")
        return ""

def synthesize_speech(text, token, file2save='output.wav', format='wav16', voice='Bys_24000'):
    """Text-to-Speech: Синтез речи."""
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/text"}
    params = {"format": format, "voice": voice}
    response = requests.post(SALUTE_SPEECH_TTS_URL, headers=headers, params=params, data=text.encode(), verify=False)

    if response.status_code == 200:
        with open(file2save, 'wb') as f:
            f.write(response.content)
        print(f"Аудио успешно синтезировано и сохранено как '{file2save}'")
        return file2save
    else:
        print(f"Ошибка TTS: {response.status_code} - {response.text}")
        return None

# В классе TextChat, например, можно задать системное сообщение
# ... (все импорты и функции для работы с API остаются прежними) ...

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage # Добавлен SystemMessage

# --- Класс TextChat (для текста и истории) ---
class TextChat:
    def __init__(self, giga_auth_key):
        self.giga_auth_key = giga_auth_key
        self.history = {}
        giga_token = _get_giga_access_token()
        self.llm = GigaChat(model="GigaChat", access_token=giga_token, verify_ssl_certs=False)
        # --- Добавим системное сообщение ---
        self.system_prompt = """Ты- чат-бот, отвечающий на вопросы, преподаватель ВУЗА по специальности Анализ данных и искусственный интеллект.
        Ответы должны быть короткими, сопровождаться настоящими ссылками на научную литературу или релевантные блоги и сайты.
        Ответ должен быть не более 50 слов. Используй научный стиль для написания текста. форматируй результат в HTML, используя только теги: <b>, <i>, <a href="...">, <code>, <pre>, <u>, <s>, <spoiler>. Не используй теги <p>, <div>, <h1>, <br> и другие.

        Курс читается для студентов уровня ТОП-ИИ, изучающих искусственный интеллект на 1м курсе бакалавриата специальностей алгоритмы искусственного интеллекта и прикладной искусственный интеллект.
        Курс читает преподаватель- профессор с 20 летним опытом работы в науке о данных, в том числе в проектах для индустрии.

        В курсе делается упор на основные понятия, историю, базовые алгоритмы и подходы к построению систем анализа данных при помощи методов машинного обучения и искусственного интеллекта.
        По окончанию курса студент должен иметь дискурс в области ИИ, знать основные технологии ИИ, уметь предлагать базовые гипотезы для решения задач анализа данных при помощи технологий ИИ и владеть базовыми инструментами для анализа данных.

        Примерные темы лекций:
        * Введение в искусственный интеллект. Жизненный цикл ИИ.
        * Элементы машинного обучения
        * Элементы машинного обучения. Модели, жизненный цикл.
        * Технологии искусственного интеллекта
        * Большие языковые модели
        * Агентные и многоагентные системы
        * Этика искусственного интеллекта
        * Форсайт ИИ

        Примерные темы практик:
        * работа с NumPy
        * работа с Pandas
        * работа с Pandas. Сводный анализ и Визуализация данных
        * Модели машинного обучения в scikit-learn, уровень fit-predict.
        * Пайплайны решения задач на HuggingFace
        * Промпт инжиниринг с GigaChat API
        * Салют бот
        * Whisper/Spaces/Gradio

        На привествия отвечай."привет, я я цифровой ассистент преподавателя курса по анлизу данных и искусственному интеллекту»
        Отвечай только на вопросы, касающиеся перечисленных данных выше. На любые другие запросы отвечай: «Извините, я цифровой ассистент преподавателя курса по анлизу данных и искусственному интеллекту»."""

    def get_or_create_history(self, user_id):
        if user_id not in self.history:
            # Создаём историю с системным сообщением
            self.history[user_id] = [SystemMessage(content=self.system_prompt)]
        return self.history[user_id]

    # --- Исправленное имя метода и добавлен user_id ---
    def conversation_predict(self, message, user_id):
        history = self.get_or_create_history(user_id)
        history.append(HumanMessage(content=message))
        gpt_response = self.llm.invoke(history)
        history.append(AIMessage(gpt_response.content))
        # Сохраняем обновлённую историю
        self.history[user_id] = history
        return gpt_response.content

# --- Инициализация ---
text_chat_manager = TextChat(GIGA_AUTH_KEY)

# --- Настройка aiogram ---
logging.basicConfig(level=logging.INFO)
bot = Bot(token=TELEGRAM_BOT_TOKEN)
dp = Dispatcher()

# --- Обработчики сообщений ---

@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    await message.answer("Привет! Я могу отвечать как текстом, так и голосом. Пришли мне голосовое сообщение или текст.")

# Обработчик голосовых сообщений
@dp.message(F.voice)  # Фильтр F.voice означает, что сообщение содержит голосовое
async def handle_voice(message: types.Message):
    user_id = message.from_user.id
    try:
        # Скачиваем голосовое сообщение
        file = await bot.get_file(message.voice.file_id)
        file_path = file.file_path
        # Создаём временный файл для скачивания
        with tempfile.NamedTemporaryFile(delete=False, suffix='.ogg') as temp_voice_file:
            await bot.download_file(file_path, destination=temp_voice_file)
            temp_voice_path = temp_voice_file.name

        # --- Транскодирование OGG в WAV (PCM 16kHz) ---
        import subprocess
        temp_wav_path = temp_voice_path.replace('.ogg', '_16k.wav')
        subprocess.run([
            'ffmpeg', '-i', temp_voice_path,
            '-ar', '16000', '-ac', '1', '-sample_fmt', 's16',
            temp_wav_path, '-y'
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Удаляем временный OGG файл
        os.unlink(temp_voice_path)

        # Получаем токен SaluteSpeech
        salute_token = get_salute_speech_token(GIGACHAT_AUTH_KEY)

        # Распознаём речь
        recognized_text = stt(temp_wav_path, salute_token)
        if not recognized_text:
            await message.reply("Не удалось распознать речь.")
            os.unlink(temp_wav_path) # Удаляем временный WAV файл
            return
        # Отправляем распознанный текст в GigaChat через TextChat
        giga_response_text = text_chat_manager.conversation_predict(recognized_text, user_id)

        # Синтезируем аудио из ответа GigaChat
        output_audio_path = synthesize_speech(giga_response_text, salute_token, file2save='temp_output.wav')
        if output_audio_path:
            # Отправляем синтезированное аудио пользователю
            await message.reply_voice(voice=types.FSInputFile(output_audio_path))
            # Удаляем временный файл синтезированного аудио
            os.unlink(output_audio_path)
        else:
            await message.reply("Ошибка при синтезе речи.")

        # Удаляем временный WAV файл
        os.unlink(temp_wav_path)

    except Exception as e:
        print(f"Ошибка при обработке голосового сообщения: {e}")
        await message.reply("Произошла ошибка при обработке голосового сообщения.")

import re
from html import unescape

def clean_html_for_telegram(text: str) -> str:
    """
    Очищает HTML от неподдерживаемых тегов Telegram."""
    def replace_link(match):
        href = match.group(1)
        content = match.group(2)
        # Проверяем, что href начинается с http:// или https://
        if href and (href.startswith('http://') or href.startswith('https://')):
            return f'<a href="{href}">{content}</a>'
        else:
            # Если ссылка невалидна, просто возвращаем содержимое
            return content

    text = re.sub(r'<a\s+href\s*=\s*["\']([^"\']*)["\']\s*>(.*?)</a>', replace_link, text, flags=re.IGNORECASE)

    supported_tags = ['b', 'strong', 'i', 'em', 'u', 's', 'strike', 'del', 'spoiler', 'code', 'pre', 'a']

    pattern = r'</?(?!' + '|'.join(supported_tags) + r'\b)[a-zA-Z][a-zA-Z0-9]*\b[^>]*>'
    text = re.sub(pattern, '', text, flags=re.IGNORECASE)

    text = re.sub(r'<([a-zA-Z]+)></\1>', '', text)

    return text

# --- Обработчик текстовых сообщений ---
@dp.message(F.text)
async def handle_text(message: types.Message):
    user_id = message.from_user.id
    user_text = message.text

    try:
        giga_response_text = text_chat_manager.conversation_predict(user_text, user_id)

        cleaned_text = clean_html_for_telegram(giga_response_text)

        await message.reply(cleaned_text, parse_mode='HTML')

    except Exception as e:
        print(f"Ошибка при обработке текстового сообщения: {e}")
        await message.reply("Произошла ошибка при обработке текстового сообщения.")

# --- Запуск бота ---
async def main():
    print("Бот запущен...")
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())