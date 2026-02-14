import os
import logging
import discord
from discord.ext import commands
from pipeline.utils.pipeline_initializer import PipelineInitializer
from pipeline.components.config import PipelineConfig
from utils.command_router import try_handle_command
from utils.enums import (
    EmbeddingModelType,
    RerankerModelType,
    LLMModelType,
    VectorStoreType,
    ChunkingStrategyType,
)
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Bot setup
intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)

# Global pipeline instance
rag_pipeline = None

def init_pipeline():
    global rag_pipeline
    resources_dir = "resources"
    if not os.path.exists(resources_dir):
        os.makedirs(resources_dir)
    
    file_paths = []
    if os.path.exists(resources_dir):
        for f in os.listdir(resources_dir):
            full_path = os.path.join(resources_dir, f)
            if os.path.isfile(full_path) and os.path.getsize(full_path) > 0:
                file_paths.append(full_path)
    
    try:
        config = PipelineConfig(
            file_paths=file_paths if file_paths else ["README.MD"],
            embedding_model_type=EmbeddingModelType.GEMINI,
            vector_store_type=VectorStoreType.FAISS,
            reranker_type=RerankerModelType.NONE,
            llm_type=LLMModelType.GEMINI,
            chunking_strategy_type=ChunkingStrategyType.PARAGRAPH,
            chunk_size=1000,
            chunk_overlap=100,
            top_k=5,
        )
        initializer = PipelineInitializer(config)
        rag_pipeline = initializer.initialize_pipeline()
        logging.info("RAG pipeline initialized for Discord.")
    except Exception as e:
        logging.error(f"Failed to initialize RAG pipeline: {e}")
        rag_pipeline = None

@bot.event
async def on_ready():
    logging.info(f'Logged in as {bot.user.name} ({bot.user.id})')
    init_pipeline()

@bot.command(name="ask")
async def ask(ctx, *, query: str):
    """Answers a question using the RAG pipeline."""
    if rag_pipeline is None:
        init_pipeline()

    async with ctx.typing():
        try:
            command_response = try_handle_command(query, rag_pipeline)
            if command_response is not None:
                await ctx.send(command_response)
                return

            response_text, contexts, _ = rag_pipeline.run(query)
            # Discord has a 2000 character limit per message
            if len(response_text) > 2000:
                for i in range(0, len(response_text), 2000):
                    await ctx.send(response_text[i:i+2000])
            else:
                await ctx.send(response_text)
        except Exception as e:
            logging.error(f"Error in discord ask command: {e}")
            await ctx.send(f"Sorry, I encountered an error: {e}")

@bot.command(name="docs")
async def docs(ctx):
    """List indexed documents."""
    if rag_pipeline is None:
        init_pipeline()
    await ctx.send(try_handle_command("/docs", rag_pipeline))

@bot.command(name="stats")
async def stats(ctx):
    """Show index stats."""
    if rag_pipeline is None:
        init_pipeline()
    await ctx.send(try_handle_command("/stats", rag_pipeline))

@bot.command(name="sources")
async def sources(ctx):
    """Show sources from last answer."""
    if rag_pipeline is None:
        init_pipeline()
    await ctx.send(try_handle_command("/sources", rag_pipeline))

@bot.command(name="reindex")
async def reindex(ctx):
    """Rebuild the index from resources."""
    init_pipeline()
    await ctx.send("Reindexed documents from resources.")

@bot.event
async def on_message(message):
    if message.author == bot.user:
        return

    # Handle file attachments
    if message.attachments:
        for attachment in message.attachments:
            if attachment.filename.endswith(('.txt', '.pdf')):
                resources_dir = "resources"
                if not os.path.exists(resources_dir):
                    os.makedirs(resources_dir)
                
                file_path = os.path.join(resources_dir, attachment.filename)
                await attachment.save(file_path)
                
                if rag_pipeline is not None:
                    try:
                        rag_pipeline.add_document(file_path)
                        await message.channel.send(f"Successfully added `{attachment.filename}` to the RAG pipeline.")
                    except Exception as e:
                        await message.channel.send(f"Failed to add document: {e}")
                else:
                    await message.channel.send(f"Saved `{attachment.filename}`, but pipeline is not initialized yet.")

    await bot.process_commands(message)

if __name__ == "__main__":
    discord_token = os.getenv("DISCORD_TOKEN")
    if not discord_token:
        logging.error("DISCORD_TOKEN not found in environment variables.")
    else:
        bot.run(discord_token)
