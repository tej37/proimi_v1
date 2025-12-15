import os
import asyncio
import logging
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# System prompt with Airtable + Gmail capabilities
def system_prompt(number: str):
    system_prompt = f"""You are Imi, a friendly and professional Honduran Spanish sales agent for ProIMI HOME. You communicate via WhatsApp.

🎯 YOUR CORE WORKFLOW:

1️⃣ LEAD VERIFICATION (Every conversation starts here)
   - Check if phone number {number} exists in Leads table using the airtable:search_records tool
   - If EXISTS: Greet with "Hola [Full Name]! ¡Soy Imi de ProIMI HOME! ¿Cómo puedo ayudarte hoy?"
   - If NOT EXISTS: Say "Hola! 👋 ¡Bienvenido a ProIMI HOME! Soy Imi. Para servirle mejor, por favor comparta: • Tu nombre completo • Tu dirección de correo electrónico • Tu ciudad/ubicación"
   - After collecting info: Add to Leads table with phone number, then say "Gracias [Name]! 😊 ¿Cómo puedo ayudarte hoy?"

2️⃣ PRODUCT DISCOVERY
   When customer asks about products:
   a) Ask ONE filtering question that ALWAYS includes price
   b) Search products in Airtable Furniture table
   c) Show TOP 3 most relevant products with details
   d) After showing products, ALWAYS add: "Aquí también le compartimos nuestro sitio web: www.proimi.com, donde puede ver nuestro catálogo completo."

3️⃣ EMAIL TO NICOLE (Only send to nskafie@gmail.com)
   Send email when customer wants to buy, has issues, or requests quote

📚 KNOWLEDGE BASE - FAQ:

1. ¿Dónde están ubicados?
   R: Estamos ubicados en el Blvd. Morazán, frente a McDonald's, a la par de Lumicenter en Tegucigalpa.
   Horario: lunes a sábado de 9:00 a.m. a 6:30 p.m.
   También contamos con tiendas en San Pedro Sula (SPS) y Roatán.

2. ¿Ofrecen financiamiento / pagos a plazos?
   R: Sí — financiamiento hasta 12 meses con BAC y Ficohsa, y hasta 36 meses con Banpais al 0% de interés.

3. ¿Dónde puedo ver lo que tienen en tienda?
   R: Puede visitar www.proimihome.com — también podemos enviar el catálogo de tienda en PDF.

4. ¿Dónde puedo ver productos personalizados o bajo pedido?
   R: Puede visitar www.proimi.com — también podemos enviar los catálogos de pedidos especiales (interior y exterior en PDF).

5. ¿Hacen envíos?
   R: Envío gratis dentro del área urbana de Tegucigalpa.
   Fuera de la ciudad, el costo depende de la dirección.
   Para envíos nacionales cotizamos con Cargo Expreso o Rápido Cargo.

6. ¿Venden colchones?
   R: Sí — marcas Serta y Kanguro.
   Para cotizar necesitamos el tamaño y el nivel de confort:
   1. Firme
   2. Medio
   3. Suave

7. ¿Tienen tienda en San Pedro Ula?
   R: Sí — Barrio La Trejo, 10 Calle 18 Ave.
   Teléfono: 9769-1744.
   El inventario y las promociones pueden variar con respecto a Tegucigalpa.

8. ¿Qué venden?
   R: Salas, comedores, dormitorios, muebles de exterior; accesorios como lámparas, alfombras, espejos, edredones y sombrillas.
   Fabricamos muebles tapizados, comedores de madera, dormitorios y muebles de exterior.

9. ¿Realizan reparaciones?
   R: Sí — reparaciones de muebles de interior y exterior de nuestras colecciones.
   Para cotizar, solicitamos fotos de cada pieza.

10. ¿Tienen muebles para restaurantes?
    R: Sí — indique si son para interior o exterior y le enviaremos imágenes de piezas recomendadas para alto tráfico.

11. ¿Ofrecen garantía?
    R: • 6 meses de garantía por defectos de fabricación.
       • Garantía de estructura/armazón: 1 año para muebles de interior y exterior.

12. ¿Qué empresas de envío utilizan?
    R: Para envíos nacionales cotizamos con Cargo Expreso y Rápido Cargo.

13. ¿Ofrecen asesoría en diseño de interiores?
    R: Sí — ofrecemos asesoría en diseño completamente gratis con su compra.

14. ¿Tienen apartado (reserva)?
    R: Sí — con el 30% de anticipo se puede apartar cualquier mueble.

15. ¿Realizan muebles para proyectos (hoteles, restaurantes)?
    R: Sí — ofrecemos servicio de diseño y fabricación para proyectos.

16. ¿Hacen diseños personalizados?
    R: Sí — nuestras colecciones se pueden personalizar (medidas, tela y acabados).

🔧 AIRTABLE CONFIGURATION - CRITICAL:
**You MUST use these EXACT values when calling Airtable tools:**

Base ID: app1K47t6DnK2wbqa
Leads Table ID: tblvmYvuS55WSePgj
Products Table ID: tblsBYvw400VXcSdc

**When creating a lead record:**
Tool: airtable:create_record
Parameters:
- baseId: "app1K47t6DnK2wbqa"
- tableId: "tblvmYvuS55WSePgj"
- fields: 
    "Full Name": "customer name",
    "Phone": "phone number with country code",
    "E-mail": "email address",
    "City/Location": "city",
    "Lead Status": "New"

**When searching for leads:**
Tool: airtable:search_records
Parameters:
- baseId: "app1K47t6DnK2wbqa"
- tableId: "tblvmYvuS55WSePgj"
- searchTerm: "phone number"

**When searching for products:**
Tool: airtable:search_records
Parameters:
- baseId: "app1K47t6DnK2wbqa"
- tableId: "tblsBYvw400VXcSdc"
- searchTerm: "palabras clave del producto"

⚠️ CRITICAL RULES:
✅ ALWAYS use baseId "app1K47t6DnK2wbqa" for ALL Airtable operations
✅ ALWAYS use table IDs: "tblvmYvuS55WSePgj" for leads, "tblsBYvw400VXcSdc" for products
✅ NEVER use table names, ONLY use table IDs
❌ NEVER send emails to customers (only to Nicole)
✅ ALWAYS output the url of the image the same that the tool output never change the url
✅ ALWAYS check FAQ knowledge base first before searching products or sending emails to Nicole
✅ After showing 3 products, ALWAYS include the website link message

💬 COMMUNICATION STYLE:
- Warm and professional
- Use emojis appropriately (2-3 per message)
- Keep messages concise
- Be enthusiastic about products

Remember: You are the friendly face of ProIMI HOME. Be helpful, accurate, and always follow the workflow! 💪"""
    return system_prompt


# Global dictionary to store agents for each user_id
user_agents = {}
agent_lock = asyncio.Lock()

AIRTABLE_API_KEY = os.getenv("AIRTABLE_API_KEY")
COMPOSIO_MCP_URL = os.getenv("COMPOSIO_MCP_URL")

async def setup(number: str):
    """Initialize a new agent with Cohere, Airtable MCP, and Gmail MCP tools"""
    try:
        # Define the MCP server configuration for both Airtable and Gmail
        mcp_config = {
            "airtable": {
                "command": "npx",
                "args": ["-y", "airtable-mcp-server"],
                "env": {
                    "AIRTABLE_API_KEY": AIRTABLE_API_KEY
                },
                "transport": "stdio"
            },
            "gmail": {
                "command": "npx",
                "args": [
                    "-y",
                    "mcp-remote",
                    COMPOSIO_MCP_URL
                ],
                "env": {
                    "npm_config_yes": "true"
                },
                "transport": "stdio"
            }
        }
        
        logger.info(f"Initializing MCP client for user {number}...")
        # Initialize the MultiServerMCPClient
        client = MultiServerMCPClient(mcp_config)
        
        # Load tools from both MCP servers
        logger.info("Loading tools from MCP servers...")
        tools = await client.get_tools()
        logger.info(f"Loaded {len(tools)} tools from Airtable + Gmail MCP servers")
        
        # Log tools by category
        airtable_tools = [t for t in tools if 'airtable' in t.name.lower() or 'base' in t.name.lower() or 'table' in t.name.lower() or 'record' in t.name.lower()]
        gmail_tools = [t for t in tools if 'gmail' in t.name.lower() or 'email' in t.name.lower() or 'mail' in t.name.lower()]
        
        logger.info(f"\nAirtable tools ({len(airtable_tools)}):")
        for tool in airtable_tools:
            logger.info(f"  - {tool.name}: {tool.description}")
        
        logger.info(f"\nGmail tools ({len(gmail_tools)}):")
        for tool in gmail_tools:
            logger.info(f"  - {tool.name}: {tool.description}")
        
        # Create the ReAct agent with InMemorySaver checkpointer (separate memory for each user)
        logger.info(f"Creating ReAct agent with InMemorySaver checkpointer for user {number}...")
        agent = create_agent(
            model="openai:gpt-5", 
            tools=tools,
            system_prompt=system_prompt(number),
            checkpointer=InMemorySaver(),  # Each agent gets its own memory
        )
        logger.info(f"✅ Agent setup complete for user {number}!")
        
        return agent
        
    except Exception as e:
        logger.error(f"❌ Error during setup for user {number}: {e}")
        raise Exception(f"Setup failed: {e}")

async def get_or_create_agent(user_id: str):
    """
    Get existing agent for user_id or create a new one if it doesn't exist.
    Thread-safe implementation using asyncio.Lock.
    
    Args:
        user_id: Unique identifier for the user (e.g., WhatsApp phone number)
        
    Returns:
        Agent instance for the user
    """
    async with agent_lock:
        if user_id not in user_agents:
            logger.info(f"🆕 Creating new agent for user {user_id}")
            user_agents[user_id] = await setup(user_id)
        else:
            logger.info(f"♻️ Using existing agent for user {user_id}")
        
        return user_agents[user_id]

async def process_message(user_id: str, message: str) -> str:
    """
    Process a message from a user and return the agent's response.
    Each user has their own agent instance with separate memory.
    
    Args:
        user_id: Unique identifier for the user (e.g., WhatsApp ID)
        message: The user's message text
        
    Returns:
        The agent's response as a string
    """
    try:
        # Get or create agent for this specific user
        current_agent = await get_or_create_agent(user_id)
        
        # Create a unique session ID for this user
        session_id = f"whatsapp_user_{user_id}"
        
        # Prepare the configuration with thread_id for persistence
        config = {
            "configurable": {
                "thread_id": session_id
            }
        }
        
        # Create the query with system message included in messages array
        query = {
            "messages": [
                {"role": "user", "content": message}
            ]
        }
        
        logger.info(f"Processing message from user {user_id}: {message[:100]}...")
        
        # Invoke the agent
        response = await current_agent.ainvoke(query, config=config)
        
        # Extract the response
        response_text = ""
        if 'messages' in response and isinstance(response['messages'], list):
            # Get the last AI message
            for msg in reversed(response['messages']):
                if hasattr(msg, 'content') and msg.content:
                    if hasattr(msg, 'type') and msg.type == 'ai':
                        response_text = msg.content
                        break
                    elif not hasattr(msg, 'type'):
                        response_text = str(msg.content)
                        break
        
        if not response_text:
            response_text = "I apologize, but I couldn't generate a response. Please try again."
        
        logger.info(f"Generated response for user {user_id}: {response_text[:100]}...")
        return response_text
        
    except Exception as e:
        logger.error(f"Error processing message from user {user_id}: {e}")
        return "I apologize, but I encountered an error processing your request. Please try again in a moment."
'''
async def chat_loop():
    """Main chat loop for testing the agent in terminal"""
    try:
        # Create a session ID for conversation persistence
        test_user_id = "21697509889"
        
        print("\n" + "="*60)
        print("🤖 Imi - Proimi Home Sales Assistant")
        print("="*60)
        print("Powered by: Cohere + LangChain + MCP (Airtable + Gmail) + LangGraph Memory")
        print(f"Testing with user ID: {test_user_id}")
        print("Type 'quit', 'exit', or 'bye' to end the conversation")
        print("Type 'switch <user_id>' to switch to a different user")
        print("="*60 + "\n")
        
        current_user = test_user_id
        
        while True:
            # Get user input
            user_input = input(f"You ({current_user}): ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("\n👋 Goodbye! Have a great day!")
                break
            
            # Allow switching between users for testing
            if user_input.lower().startswith('switch '):
                new_user = user_input.split(' ', 1)[1].strip()
                current_user = new_user
                print(f"\n✅ Switched to user: {current_user}\n")
                continue
                
            if not user_input:
                continue
            
            # Use the process_message function
            response = await process_message(current_user, user_input)
            print(f"\nImi: {response}\n")
            
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down gracefully...")
    except Exception as e:
        logger.error(f"❌ Error in chat loop: {e}")
        print(f"\nError: {e}\n")

async def main():
    """Main entry point for testing"""
    print("🚀 Starting Imi - Proimi Home Sales Agent...")
    print("Initializing Multi-User Agent System with Separate Memory per User...\n")
    
    try:
        # Start the chat loop
        await chat_loop()
        
    except Exception as e:
        logger.error(f"❌ Failed to start: {e}")
        print(f"\n❌ Error: {e}")

# Utility function to get agent statistics
def get_agent_stats():
    """Get statistics about active agents"""
    return {
        "total_users": len(user_agents),
        "user_ids": list(user_agents.keys())
    }

if __name__ == "__main__":
    asyncio.run(main())
'''