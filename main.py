# main.py
from openai import OpenAI
import anthropic
import gradio as gr
from dotenv import load_dotenv
import os
import json

# Load environment variables from .env file
load_dotenv()

# Initialize API clients
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# File to store persistent data
PERSISTENCE_FILE = "form_data.json"


def save_form_data(job_description, resume, llm_choice):
    """Save form data to JSON file"""
    try:
        current_dir = os.getcwd()
        file_path = os.path.join(current_dir, PERSISTENCE_FILE)

        data = {
            "job_description": job_description or "",
            "resume": resume or "",
            "llm_choice": llm_choice or "OpenAI GPT-4",
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        return True

    except Exception as e:
        print(f"Error saving form data: {e}")
        return False


def load_form_data():
    """Load form data from JSON file"""
    try:
        current_dir = os.getcwd()
        file_path = os.path.join(current_dir, PERSISTENCE_FILE)

        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return (
                    data.get("job_description", ""),
                    data.get("resume", ""),
                    data.get("llm_choice", "OpenAI GPT-4"),
                )

    except Exception as e:
        print(f"Error loading form data: {e}")

    return "", "", "OpenAI GPT-4"


def generate_cover_letter_openai(job_description, resume):
    """Generate cover letter using OpenAI GPT-4"""
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant that creates professional cover letters.",
        },
        {
            "role": "user",
            "content": (
                f"Given the following job description and resume, create a professional cover letter:\n\n"
                f"Job Description:\n{job_description}\n\n"
                f"Resume:\n{resume}\n\n"
            ),
        },
    ]

    response = openai_client.chat.completions.create(
        model="gpt-4", messages=messages, max_tokens=1500, temperature=0.7
    )

    return response.choices[0].message.content.strip()


def generate_cover_letter_anthropic(job_description, resume):
    """Generate cover letter using Anthropic Claude"""
    prompt = f"""Given the following job description and resume, create a professional cover letter:

Job Description:
{job_description}

Resume:
{resume}

Please write a compelling and professional cover letter that:
- Highlights relevant experience from the resume
- Addresses the specific requirements mentioned in the job description
- Shows enthusiasm for the role and company
- Maintains a professional yet personable tone
- Is concise but comprehensive"""

    response = anthropic_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1500,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.content[0].text.strip()


def generate_cover_letter(job_description, resume, llm_choice):
    """Main function that routes to the selected LLM"""
    try:
        if llm_choice == "OpenAI GPT-4":
            return generate_cover_letter_openai(job_description, resume)
        elif llm_choice == "Anthropic Claude":
            return generate_cover_letter_anthropic(job_description, resume)
        else:
            return "Please select a valid LLM option."
    except Exception as e:
        return f"Error generating cover letter: {str(e)}"


def create_interface():
    """Create and configure the Gradio interface"""

    # Load saved data on app startup
    saved_job_desc, saved_resume, saved_llm = load_form_data()

    with gr.Blocks(title="Cover Letter Generator") as app:
        gr.Markdown("# 📝 Cover Letter Generator")
        gr.Markdown(
            "Generate professional cover letters using either OpenAI GPT-4 or Anthropic Claude"
        )

        with gr.Row():
            with gr.Column(scale=2):
                job_description = gr.Textbox(
                    label="Job Description",
                    placeholder="Paste the job description here...",
                    lines=8,
                    value=saved_job_desc,
                )
                resume = gr.Textbox(
                    label="Resume",
                    placeholder="Paste your resume text here...",
                    lines=12,
                    value=saved_resume,
                )

            with gr.Column(scale=1):
                llm_choice = gr.Dropdown(
                    choices=["OpenAI GPT-4", "Anthropic Claude"],
                    value=saved_llm,
                    label="Choose LLM",
                    info="Select which AI model to use",
                )

                generate_btn = gr.Button(
                    "🚀 Generate Cover Letter", variant="primary", size="lg"
                )

                load_btn = gr.Button("📂 Load Saved Data", variant="secondary")
                save_btn = gr.Button("💾 Save Form Data", variant="secondary")
                clear_btn = gr.Button("🗑️ Clear All", variant="secondary")

        cover_letter_output = gr.Textbox(
            label="Generated Cover Letter",
            placeholder="Your generated cover letter will appear here...",
            lines=20,
            show_copy_button=True,
        )

        # Event handler functions
        def generate_and_save(job_desc, resume_text, llm):
            """Generate cover letter and auto-save form data"""
            save_form_data(job_desc, resume_text, llm)
            return generate_cover_letter(job_desc, resume_text, llm)

        def load_saved_data():
            """Load saved form data"""
            saved_job_desc, saved_resume, saved_llm = load_form_data()
            current_dir = os.getcwd()
            file_path = os.path.join(current_dir, PERSISTENCE_FILE)

            if saved_job_desc or saved_resume:
                return (
                    saved_job_desc,
                    saved_resume,
                    saved_llm,
                    f"✅ Data loaded from: {file_path}",
                )
            else:
                return (
                    "",
                    "",
                    "OpenAI GPT-4",
                    f"📁 No saved data found at: {file_path}",
                )

        def manual_save(job_desc, resume_text, llm):
            """Manually save form data"""
            success = save_form_data(job_desc, resume_text, llm)
            current_dir = os.getcwd()
            file_path = os.path.join(current_dir, PERSISTENCE_FILE)

            if success:
                return f"✅ Form data saved to: {file_path}"
            else:
                return f"❌ Failed to save data to: {file_path}"

        def clear_all():
            """Clear form and delete saved data"""
            try:
                current_dir = os.getcwd()
                file_path = os.path.join(current_dir, PERSISTENCE_FILE)

                if os.path.exists(file_path):
                    os.remove(file_path)
                    return (
                        "",
                        "",
                        "OpenAI GPT-4",
                        f"✅ All data cleared and file deleted: {file_path}",
                    )
                else:
                    return (
                        "",
                        "",
                        "OpenAI GPT-4",
                        "✅ Form cleared (no saved file found)",
                    )
            except Exception as e:
                return "", "", "OpenAI GPT-4", f"❌ Error clearing data: {e}"

        def auto_load_on_startup():
            """Auto-load data when interface loads (for browser refresh)"""
            saved_job_desc, saved_resume, saved_llm = load_form_data()
            if saved_job_desc or saved_resume:
                return (
                    saved_job_desc,
                    saved_resume,
                    saved_llm,
                    "🔄 Data automatically loaded",
                )
            else:
                return "", "", "OpenAI GPT-4", ""

        # Wire up event handlers
        generate_btn.click(
            generate_and_save,
            inputs=[job_description, resume, llm_choice],
            outputs=[cover_letter_output],
        )

        load_btn.click(
            load_saved_data,
            outputs=[job_description, resume, llm_choice, cover_letter_output],
        )

        save_btn.click(
            manual_save,
            inputs=[job_description, resume, llm_choice],
            outputs=[cover_letter_output],
        )

        clear_btn.click(
            clear_all,
            outputs=[job_description, resume, llm_choice, cover_letter_output],
        )

        # Auto-load data when the app interface loads (handles browser refresh)
        app.load(
            auto_load_on_startup,
            outputs=[job_description, resume, llm_choice, cover_letter_output],
        )

    return app


# Run the application
if __name__ == "__main__":
    interface = create_interface()
    interface.launch(debug=True)
