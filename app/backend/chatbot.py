import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Union

from openai import AsyncOpenAI, APIError # Import APIError

Message = Union[str, List[Dict]]


class Chatbot:
    """
    A class representing a chatbot.

    Args:
        config (dict): Configuration settings for the chatbot.
        logger: Logger object for logging messages.

    Public Methods:
        stream: Streams the chatbot's response based on the query and other parameters.
    """

    def __init__(self, config, logger):
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        self.logger = logger
        self.config = config
        self.llms_config = self.config.get("llms", [])
        self.system_template = self.config.get("system_template", "")
        self.translate_system_template = self.config.get(
            "translate_system_template", ""
        )

        # This mapping is used to convert language codes to their full names.
        self.language_mapping = {
            "en": "English",
            "fr": "French",
            "de": "German",
            "es": "Spanish",
            "cn": "Chinese",
            "jp": "Japanese",
        }

    def _merge_messages(self, msg1: Message, msg2: Message) -> List[Dict]:
        def _normalize(msg: Message) -> List[Dict]:
            if isinstance(msg, str):
                return [{"type": "text", "text": msg}]
            return msg
        
        msg1_list = _normalize(msg1)
        msg2_list = _normalize(msg2)

        all_texts = [
            item["text"]
            for item in msg1_list + msg2_list
            if item["type"] == "text"
        ]
        merged_text = " ".join(all_texts).strip()

        all_images = [
            item for item in msg1_list + msg2_list if item["type"] == "image_url"
        ]
        
        result = []
        if merged_text:
            result.append({"type": "text", "text": merged_text})
        elif all_images:
            # Ensure a text element is always present if there are images (some models require it)
            result.append({"type": "text", "text": ""})
        
        # Add images, ensuring they have valid structure
        for img_item in all_images:
            if isinstance(img_item, dict) and "image_url" in img_item:
                # Verify the image_url structure is correct
                if isinstance(img_item["image_url"], dict) and "url" in img_item["image_url"]:
                    result.append(img_item)
                else:
                    self.logger.warning(f"Invalid image_url structure: {img_item}")
            else:
                self.logger.warning(f"Invalid image item: {img_item}")
        
        return result

    def _fix_conversation(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Fixes the conversation format to ensure proper structure.
        This method ensures that the first message is from the user and that
        consecutive messages from the same role are merged into one.
        This is important for Mistral compatibility.

        Args:
            messages (list): List of messages in the conversation.
        Returns:
            list: Fixed list of messages.
        """
        fixed = []

        # Handle optional system
        if messages and messages[0]["role"] == "system":
            fixed.append(messages[0])
            messages = messages[1:]

        # Ensure first is user for Mistral compatibility
        if not messages or messages[0]["role"] != "user":
            fixed.append({"role": "user", "content": "Hello!"})
            last_role = "user"
        else:
            fixed.append(messages[0])
            last_role = messages[0]["role"]

        for msg in messages[1:]:
            if msg["role"] == last_role:
                # Merge content into the last message to avoid two consecutive messages of the same role
                fixed[-1]["content"] = self._merge_messages(fixed[-1]["content"], msg["content"])
            else:
                fixed.append(msg)
                last_role = msg["role"]

        return fixed

    async def stream(self, model: str, input_messages: List[Dict[str, str]], language: str,
                     rag_engine=None, rag_params: Dict = None):
        """
        Streams the chatbot's response based on the query and other parameters.

        Args:
            model (str): The model to use for the chatbot.
            input_messages (list): List of messages to send to the chatbot.
            language (str): The language to use.
            rag_engine: Optional RAGEngine instance for context augmentation.
            rag_params: Optional dict with rag_enabled, temperature, top_k keys.

        Yields:
            dict: The chatbot's response data.
        """
        if rag_params is None:
            rag_params = {}
        
        selected_config = next( # Get the selected model configuration
            (item for item in self.llms_config if item["name"] == model), None
        )
        if selected_config:
            try: # Initialize the LLM
                llm = AsyncOpenAI( 
                    api_key=selected_config.get("api_key"),
                    base_url=selected_config.get("inference_endpoint"),
                )
            except Exception as e:
                self.logger.error(f"Error initializing LLM: {e}")
                yield {"type": "error", "message": f"Error initializing LLM: {e}"}
                return
        else:
            yield {"type": "error", "message": f"Model configuration for '{model}' not found."}
            return

     
        # Translate a string to English
        async def _translate_to_english(text_to_translate: str):
            translate_messages = []
            content = self.translate_system_template
            if content != "":
                translate_messages.append({"role": "system", "content": content})
            translate_messages.append({"role": "user", "content": f"Text to translate:{text_to_translate}"})

            try:
                english_query = await llm.chat.completions.create(
                    messages=translate_messages,
                    model=selected_config.get("model_name"),
                    max_completion_tokens=selected_config.get("max_tokens"),
                    temperature=selected_config.get("temperature"),
                    top_p=selected_config.get("top_p"),
                    presence_penalty=selected_config.get("presence_penalty"),
                    frequency_penalty=selected_config.get("frequency_penalty"),
                )
            except APIError as e:
                self.logger.error(f"OpenAI API error during translation: {e}")
                raise  # Re-raise the exception to be caught by the caller
            except Exception as e:
                self.logger.error(f"Unexpected error during translation: {e}")
                raise # Re-raise the exception to be caught by the caller


            english_query = ( # Some cleanup of the response
                str(english_query.choices[0].message.content)
                .replace("English:", "")
                .replace("Answer:", "")
                .replace("English translation:", "")
                .replace("Translation:", "")
                .strip()
                .lstrip("\t")
            )

            return english_query

        try:
            if language != "en":
                # Translate the last message (query) to English
                if isinstance(input_messages[-1]["content"], str):
                    input_messages[-1]["content"] = await _translate_to_english(input_messages[-1]["content"])
                elif isinstance(input_messages[-1]["content"], list):
                    # If the last message is a list, translate the text in the {"type": "text", "text": value} item
                    for item in input_messages[-1]["content"]:
                        if item["type"] == "text":
                            item["text"] = await _translate_to_english(item["text"])
        except (APIError, Exception) as e:
            error_message = f"Error during translation: {e}"
            yield {"type": "error", "message": error_message}
            return


        messages = []
        rag_sources = []
        rag_embedding_model = None

        # Add system message if it exists
        system_content = self.system_template.format(
            language=self.language_mapping.get(language, "English")
        )

        # RAG context augmentation
        if rag_engine and rag_params.get("rag_enabled"):
            try:
                # Extract the user query text from the last message
                last_msg = input_messages[-1]
                if isinstance(last_msg["content"], str):
                    query_text = last_msg["content"]
                elif isinstance(last_msg["content"], list):
                    query_text = " ".join(
                        item.get("text", "") for item in last_msg["content"] if item.get("type") == "text"
                    )
                else:
                    query_text = str(last_msg["content"])

                top_k = rag_params.get("top_k", 5)
                context, rag_sources, rag_embedding_model = await rag_engine.get_rag_context(query_text, top_k=top_k)

                if context:
                    rag_instruction = (
                        "\n\n--- RELEVANT CONTEXT ---\n"
                        "Use the following context to answer the user's question. "
                        "If the context is relevant, base your answer on it and cite the sources. "
                        "If the context is not relevant to the question, you can ignore it.\n\n"
                        f"{context}\n"
                        "--- END CONTEXT ---"
                    )
                    system_content = system_content + rag_instruction
                    self.logger.info(f"RAG: injected {len(rag_sources)} sources into context")
            except Exception as e:
                self.logger.error(f"RAG context retrieval failed: {e}")
                # Continue without RAG context

        if system_content != "":
            messages.append({"role": "system", "content": system_content})
        
        # Add the messages to the conversation
        for msg in input_messages:
            # If the model does not support vision and the message is not a string, clean it up
            if not selected_config.get("supports_vision") and not isinstance(msg["content"], str):
                new_content = [] 
                for item in msg["content"]:
                    for key, value in item.items():
                        if key == "text":
                            new_content.append({"type": "text", "text": value})
                messages.append({"role": msg["role"], "content": new_content})    
            else:
                messages.append(msg)

        messages = self._fix_conversation(messages)

        # Log messages for multimodal models (truncate base64 images for logging)
        if selected_config.get("supports_vision"):
            import json
            # Create a copy for logging (truncate base64 images)
            log_messages = []
            for msg in messages:
                log_msg = msg.copy()
                if isinstance(msg.get("content"), list):
                    log_content = []
                    for item in msg["content"]:
                        if item.get("type") == "image_url":
                            img_url = item.get("image_url", {}).get("url", "")
                            if img_url:
                                # Truncate for logging
                                truncated = img_url[:50] + "..." if len(img_url) > 50 else img_url
                                log_content.append({"type": "image_url", "image_url": {"url": truncated}})
                            else:
                                log_content.append({"type": "image_url", "image_url": {"url": "MISSING"}})
                        else:
                            log_content.append(item)
                    log_msg["content"] = log_content
                log_messages.append(log_msg)
            self.logger.info(f"Multimodal model - Messages to send: {json.dumps(log_messages, indent=2)}")

        # Use RAG temperature if provided, otherwise use model config
        temperature = selected_config.get("temperature")
        if rag_params.get("rag_enabled") and rag_params.get("temperature") is not None:
            temperature = rag_params["temperature"]

        try:
            # Create a function to call
            resp = await llm.chat.completions.create(
                messages=messages,
                model=selected_config.get("model_name"),
                max_completion_tokens=selected_config.get("max_tokens"),
                temperature=temperature,
                top_p=selected_config.get("top_p"),
                presence_penalty=selected_config.get("presence_penalty"),
                frequency_penalty=selected_config.get("frequency_penalty"),
                stream=True,
            )
        except APIError as e:
            error_message = f"OpenAI API error: {e}"
            yield {"type": "error", "message": error_message}
            return
        except Exception as e:
            error_message = f"Unexpected error creating stream: {e}"
            yield {"type": "error", "message": error_message}
            return


        try:
            async for chunk in resp:
                if chunk.choices == []:  # Last chunk
                    break
                if chunk.choices[0].delta.content:
                    delta = chunk.choices[0].delta.content
                    data = {"type": "token", "token": delta}
                    yield data
        except APIError as e:
            error_message = f"OpenAI API error during streaming: {e}"
            yield {"type": "error", "message": error_message}
            return
        except Exception as e:
            error_message = f"Unexpected error during streaming: {e}"
            yield {"type": "error", "message": error_message}
            return

        # Send RAG sources if available
        if rag_sources:
            yield {"type": "sources", "sources": rag_sources, "embedding_model": rag_embedding_model}

        yield {"type": "job_done"}
