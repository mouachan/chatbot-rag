export class Query {
  content: string;
  language: string;
  timestamp: Date;
  file: File | null;
  type = 'Query';

  constructor(
    content: string = '',
    language: string = '',
    timestamp: Date = new Date(),
    file: File | null = null
  ) {
    this.content = content;
    this.language = language;
    this.timestamp = timestamp;
    this.file = file;
  }
}

export interface RagSource {
  filename: string;
  source_type: string;
  source_url: string | null;
  similarity: number;
}

export interface RagConfig {
  rag_enabled: boolean;
  temperature: number;
  chunk_size: number;
  chunk_overlap: number;
  top_k: number;
}

export interface RagDocument {
  id: number;
  filename: string;
  source_type: string;
  source_url: string | null;
  mime_type: string | null;
  file_size: number | null;
  chunk_count: number;
  chunk_size: number;
  chunk_overlap: number;
  ingested_at: string;
  status: string;
}

export class Answer {
  content: string;
  timestamp: Date;
  file: File | null;
  sources: RagSource[];
  embedding_model: string | null;
  type = 'Answer';

  constructor(
    content: string,
    timestamp,
    file: File | null = null,
    sources: RagSource[] = [],
    embedding_model: string | null = null
  ) {
    this.content = content;
    this.timestamp = timestamp;
    this.file = file;
    this.sources = sources;
    this.embedding_model = embedding_model;
  }
}

export class MessageContent {
  messageContent: Query | Answer;

  constructor(messageContent: Query | Answer) {
    this.messageContent = messageContent;
  }
}

export class MessageHistory {
  messages: MessageContent[];

  constructor(messages: MessageContent[]) {
    this.messages = messages;
  }
}

export class Models {
  name: string;

  constructor(name: string) {
    this.name = name;
  }
}
