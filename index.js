import dotenv from "dotenv";
dotenv.config();

import { OpenAIEmbeddings } from "@langchain/openai";
import { MemoryVectorStore } from "langchain/vectorstores/memory";

async function main() {
  const embeddings = new OpenAIEmbeddings({
    apiKey: process.env.OPENAI_API_KEY,
  });

  const vectorStore = new MemoryVectorStore(embeddings);

  await vectorStore.addDocuments([
    { pageContent: "Dijkstra algorithm with discount" },
    { pageContent: "Vector databases store embeddings" },
    { pageContent: "LangChain uses retrievers for RAG" },
  ]);

  const retriever = vectorStore.asRetriever({ k: 2 });

  const docs = await retriever.getRelevantDocuments(
    "How does Dijkstra with discount work?"
  );

  docs.forEach((doc, i) => {
    console.log(`Result ${i + 1}:`, doc.pageContent);
  });
}

main();
