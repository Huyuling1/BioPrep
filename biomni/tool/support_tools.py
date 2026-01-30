import base64
import os, sys, json, pickle, hashlib, inspect, re
import queue
import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_output
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional
from tree_sitter_languages import get_language, get_parser
from io import StringIO

# Create a persistent namespace that will be shared across all executions
_persistent_namespace = {}

# Global list to store captured plots
_captured_plots = []

# Path to the execution log notebook
_notebook_log_path: Optional[str] = None


def _init_notebook_log(log_dir: str = "logs/exe_logs", filename: str = None) -> str:
    """Initialize a new notebook log file for recording executed code.
    
    Args:
        log_dir: Directory to store log notebooks
        filename: Optional filename, defaults to execution_log_YYYYMMDD_HHMM.ipynb
    
    Returns:
        Path to the created notebook file
    """
    global _notebook_log_path
    
    # Create log directory if needed
    os.makedirs(log_dir, exist_ok=True)
    
    # Generate filename with timestamp
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"execution_log_{timestamp}.ipynb"
    
    _notebook_log_path = os.path.join(log_dir, filename)
    
    # Create empty notebook using nbformat
    nb = new_notebook()
    nb.metadata.update({
        "biomni_execution_log": True,
        "created_at": datetime.now().isoformat()
    })
    
    # Add header cell
    header_cell = new_code_cell(source=f"# Biomni Execution Log\n# Created: {datetime.now().isoformat()}")
    nb.cells.append(header_cell)
    
    with open(_notebook_log_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)
    
    print(f"[Notebook Log] Initialized: {_notebook_log_path}")
    return _notebook_log_path


def _append_to_notebook(code: str, output: str, agent_name: str = "Unknown"):
    """Append a code cell with its output to the execution log notebook.
    
    Args:
        code: The executed Python code
        output: The execution output/result
        agent_name: Name of the agent that executed the code (Executor/Evaluator)
    """
    global _notebook_log_path
    
    if _notebook_log_path is None or not os.path.exists(_notebook_log_path):
        # Auto-initialize if not done
        _init_notebook_log()
    
    # Read existing notebook using nbformat
    with open(_notebook_log_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
    
    # Create comment cell with metadata
    cell_count = len(nb.cells)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    comment_cell = new_code_cell(source=f"# [{cell_count}] {agent_name} | {timestamp}")
    comment_cell.outputs = []
    
    # Create code cell with output
    code_cell = new_code_cell(source=code)
    if output:
        code_cell.outputs = [new_output(output_type="stream", name="stdout", text=output)]
    else:
        code_cell.outputs = []
    
    nb.cells.append(comment_cell)
    nb.cells.append(code_cell)
    
    # Write back using nbformat
    with open(_notebook_log_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)


def get_notebook_log_path() -> Optional[str]:
    """Get the current notebook log file path."""
    return _notebook_log_path


def execute_in_kernel(command: str, connection_file: str) -> str:
    """Executes command in a shared Jupyter kernel."""
    try:
        from jupyter_client import BlockingKernelClient
    except ImportError:
        return "Error: jupyter_client not installed. Cannot use shared kernel."

    client = BlockingKernelClient()
    client.load_connection_file(connection_file)
    client.start_channels()

    try:
        msg_id = client.execute(command)
        
        output_text = []
        global _captured_plots
        
        while True:
            try:
                msg = client.get_iopub_msg(timeout=30) 
                
                if msg['parent_header'].get('msg_id') != msg_id:
                    continue
                    
                msg_type = msg['header']['msg_type']
                content = msg['content']
                
                if msg_type == 'stream':
                    output_text.append(content['text'])
                elif msg_type == 'execute_result':
                    if 'text/plain' in content['data']:
                        output_text.append(content['data']['text/plain'])
                elif msg_type == 'display_data':
                    if 'image/png' in content['data']:
                        img_b64 = content['data']['image/png']
                        plot_data = f"data:image/png;base64,{img_b64}"
                        if plot_data not in _captured_plots:
                            _captured_plots.append(plot_data)
                elif msg_type == 'error':
                    output_text.append(f"\n{content['ename']}: {content['evalue']}\n")
                elif msg_type == 'status':
                    if content['execution_state'] == 'idle':
                        break
            except queue.Empty:
                output_text.append("\nTimeout waiting for kernel output.\n")
                break
        
        final_output = "".join(output_text)
        
        # Log to notebook
        try:
            _append_to_notebook(command, final_output, agent_name="SharedKernel")
        except Exception as e:
            print(f"Warning: Failed to log to notebook: {e}")
            
        return final_output
    except Exception as e:
        return f"Kernel execution error: {str(e)}"
    finally:
        client.stop_channels()


def run_python_repl(command: str, agent_name: str = "Agent") -> str:
    """Executes the provided Python command in a persistent environment and returns the output.
    Variables defined in one execution will be available in subsequent executions.
    
    Uses shared Jupyter kernel if BIOMNI_KERNEL_FILE env var is set, otherwise falls back
    to local exec() with module-level _persistent_namespace.
    
    Args:
        command: Python code to execute
        agent_name: Name of the agent for notebook logging (default: "Agent")
    """

    command = command.strip("```").strip()
    kernel_file = os.environ.get("BIOMNI_KERNEL_FILE")
    
    if kernel_file and os.path.exists(kernel_file):
        # Use shared kernel for cross-agent state persistence
        result = _execute_on_shared_kernel(command, kernel_file)
    else:
        # Fallback to local exec()
        result = _execute_locally(command)
    
    # Log to notebook if enabled (BIOMNI_LOG_NOTEBOOK env var)
    if os.environ.get("BIOMNI_LOG_NOTEBOOK", "").lower() in ("1", "true", "yes"):
        try:
            _append_to_notebook(command, result, agent_name)
        except Exception as e:
            print(f"[Notebook Log] Warning: Failed to log to notebook: {e}")
    
    return result


def _execute_on_shared_kernel(command: str, kernel_file: str) -> str:
    """Execute code on a shared Jupyter kernel via BlockingKernelClient.
    
    This enables variable sharing between Executor and Evaluator agents
    since they connect to the same kernel.
    """
    try:
        from jupyter_client import BlockingKernelClient
    except ImportError:
        print("Warning: jupyter_client not installed, falling back to local exec()")
        return _execute_locally(command)
    
    kc = BlockingKernelClient()
    try:
        kc.load_connection_file(kernel_file)
        kc.start_channels()
        kc.wait_for_ready(timeout=30)
        
        msg_id = kc.execute(command)
        output_parts = []
        
        # Consume iopub messages until kernel is idle
        while True:
            try:
                msg = kc.get_iopub_msg(timeout=120)
                msg_type = msg["msg_type"]
                content = msg["content"]
                
                if msg_type == "stream":
                    text = content.get("text", "")
                    if text:
                        output_parts.append(text)
                elif msg_type == "execute_result":
                    data = content.get("data", {})
                    text_plain = data.get("text/plain", "")
                    if text_plain:
                        output_parts.append(str(text_plain))
                elif msg_type == "error":
                    ename = content.get("ename", "Error")
                    evalue = content.get("evalue", "")
                    output_parts.append(f"Error: {ename}: {evalue}")
                elif msg_type == "display_data":
                    # Handle plots - extract base64 image data
                    data = content.get("data", {})
                    if "image/png" in data:
                        # Store the full base64 for potential capture
                        img_b64 = data["image/png"]
                        output_parts.append(f"[Plot generated: {len(img_b64)} bytes]")
                        # Also add to captured plots
                        global _captured_plots
                        plot_data = f"data:image/png;base64,{img_b64}"
                        if plot_data not in _captured_plots:
                            _captured_plots.append(plot_data)
                elif msg_type == "status" and content.get("execution_state") == "idle":
                    break
            except Exception as e:
                # Timeout or other error - stop waiting
                break
        
        return "".join(output_parts)
    except Exception as e:
        return f"Error executing on shared kernel: {str(e)}"
    finally:
        try:
            kc.stop_channels()
        except Exception:
            pass


def _execute_locally(command: str) -> str:
    """Execute code locally using exec() with persistent namespace. 
    Fallback when shared kernel is not available.
    """
    old_stdout = sys.stdout
    sys.stdout = mystdout = StringIO()

    global _persistent_namespace

    try:
        # Apply matplotlib monkey patches before execution
        _apply_matplotlib_patches()

        # Execute the command in the persistent namespace
        exec(command, _persistent_namespace)
        output = mystdout.getvalue()
    except Exception as e:
        output = f"Error: {str(e)}"
    finally:
        sys.stdout = old_stdout
    return output


def _capture_matplotlib_plots():
    """Capture any matplotlib plots that might have been generated during execution."""
    global _captured_plots
    try:
        import matplotlib.pyplot as plt

        # Check if there are any active figures
        if plt.get_fignums():
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)

                # Save figure to base64
                buffer = io.BytesIO()
                fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
                buffer.seek(0)

                # Convert to base64
                image_data = base64.b64encode(buffer.getvalue()).decode("utf-8")
                plot_data = f"data:image/png;base64,{image_data}"

                # Add to captured plots if not already there
                if plot_data not in _captured_plots:
                    _captured_plots.append(plot_data)

                # Close the figure to free memory
                plt.close(fig)

    except ImportError:
        # matplotlib not available
        pass
    except Exception as e:
        print(f"Warning: Could not capture matplotlib plots: {e}")


def _apply_matplotlib_patches():
    """Apply simple monkey patches to matplotlib functions to automatically capture plots."""
    try:
        import matplotlib.pyplot as plt

        # Only patch if matplotlib is available and not already patched
        if hasattr(plt, "_biomni_patched"):
            return

        # Store original functions
        original_show = plt.show
        original_savefig = plt.savefig

        def show_with_capture(*args, **kwargs):
            """Enhanced show function that captures plots before displaying them."""
            # Capture any plots before showing
            _capture_matplotlib_plots()
            # Print a message to indicate plot was generated
            print("Plot generated and displayed")
            # Call the original show function
            return original_show(*args, **kwargs)

        def savefig_with_capture(*args, **kwargs):
            """Enhanced savefig function that captures plots after saving them."""
            # Get the filename from args if provided
            filename = args[0] if args else kwargs.get("fname", "unknown")
            # Call the original savefig function
            result = original_savefig(*args, **kwargs)
            # Capture the plot after saving
            _capture_matplotlib_plots()
            # Print a message to indicate plot was saved
            print(f"Plot saved to: {filename}")
            return result

        # Replace functions with enhanced versions
        plt.show = show_with_capture
        plt.savefig = savefig_with_capture

        # Mark as patched to avoid double-patching
        plt._biomni_patched = True

    except ImportError:
        # matplotlib not available
        pass
    except Exception as e:
        print(f"Warning: Could not apply matplotlib patches: {e}")


def get_captured_plots():
    """Get all captured matplotlib plots."""
    global _captured_plots
    return _captured_plots.copy()


def clear_captured_plots():
    """Clear all captured matplotlib plots."""
    global _captured_plots
    _captured_plots = []


def read_function_source_code(function_name: str) -> str:
    """Read the source code of a function from any module path.

    Parameters
    ----------
        function_name (str): Fully qualified function name (e.g., 'bioagentos.tool.support_tools.write_python_code')

    Returns
    -------
        str: The source code of the function

    """
    import importlib
    import inspect

    # Split the function name into module path and function name
    parts = function_name.split(".")
    module_path = ".".join(parts[:-1])
    func_name = parts[-1]

    try:
        # Import the module
        module = importlib.import_module(module_path)

        # Get the function object from the module
        function = getattr(module, func_name)

        # Get the source code of the function
        source_code = inspect.getsource(function)

        return source_code
    except (ImportError, AttributeError) as e:
        return f"Error: Could not find function '{function_name}'. Details: {str(e)}"


# def request_human_feedback(question, context, reason_for_uncertainty):
#     """
#     Request human feedback on a question.

#     Parameters:
#         question (str): The question that needs human feedback.
#         context (str): Context or details that help the human understand the situation.
#         reason_for_uncertainty (str): Explanation for why the LLM is uncertain about its answer.

#     Returns:
#         str: The feedback provided by the human.
#     """
#     print("Requesting human feedback...")
#     print(f"Question: {question}")
#     print(f"Context: {context}")
#     print(f"Reason for Uncertainty: {reason_for_uncertainty}")

#     # Capture human feedback
#     human_response = input("Please provide your feedback: ")

#     return human_response


def download_synapse_data(
    entity_ids: str | list[str],
    download_location: str = ".",
    follow_link: bool = False,
    recursive: bool = False,
    timeout: int = 300,
    entity_type: str = "dataset",
):
    """Download data from Synapse using entity IDs.

    Uses the synapse CLI to download files, folders, or projects from Synapse.
    Requires SYNAPSE_AUTH_TOKEN environment variable for authentication.
    Automatically installs synapseclient if not available.

    CRITICAL: Always check entity type from query_synapse() search results or user hints and pass the correct entity_type!
    The default entity_type="dataset" may not be appropriate for your entity.

    IMPORTANT: Multiple entity IDs are only supported for entity_type="file".
    For datasets, folders, and projects, only a single entity_id is supported.

    Parameters
    ----------
    entity_ids : str or list of str
        Synapse entity ID(s) to download.
        - For files: Can be a single ID string or list of ID strings
        - For datasets/folders/projects: Must be a single ID string only
    download_location : str, default "."
        Directory where files will be downloaded (current directory by default)
    follow_link : bool, default False
        Whether to follow links to download the linked entity
    recursive : bool, default False
        Whether to recursively download folders and their contents
        ONLY valid for entity_type="folder" - ignored for other types
    timeout : int, default 300
        Timeout in seconds for each download operation
    entity_type : str, default "dataset"
        Type of Synapse entity ("dataset", "file", "folder", "project")
        MUST match the actual entity type from search results or user hints!
        The default "dataset" should only be used for actual datasets.
        Check the 'node_type' field in search results to determine correct type.

    Returns
    -------
    dict
        Dictionary containing download results and any errors

    Notes
    -----
    Requires SYNAPSE_AUTH_TOKEN environment variable with your Synapse personal
    access token for authentication.

    AGENT USAGE GUIDANCE:
    1. Always check the 'node_type' field from query_synapse() search results or user hints
    2. Pass the correct entity_type parameter matching the node_type
    3. Do NOT rely on the default entity_type="dataset" unless confirmed
    4. For multiple downloads, ensure all entities are of type "file"
    5. Only use recursive=True with entity_type="folder"

    Examples
    --------
    # After searching with query_synapse(), check node_type and use appropriate entity_type:

    # If search result shows 'node_type': 'dataset'
    download_synapse_data("syn123456", entity_type="dataset")

    # If search result shows 'node_type': 'file'
    download_synapse_data("syn654321", entity_type="file")

    # If search result shows 'node_type': 'folder'
    download_synapse_data("syn789012", entity_type="folder", recursive=True)

    # Multiple files (only if all are 'node_type': 'file')
    download_synapse_data(["syn111", "syn222"], entity_type="file")
    """
    import os
    import subprocess

    # Check for required authentication token
    synapse_token = os.environ.get("SYNAPSE_AUTH_TOKEN")
    if not synapse_token:
        return {
            "success": False,
            "error": "SYNAPSE_AUTH_TOKEN environment variable is required for downloading",
            "suggestion": "Set SYNAPSE_AUTH_TOKEN with your Synapse personal access token",
        }

    # Check if synapse CLI is available
    try:
        subprocess.run(["synapse", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        try:
            # Try to install synapseclient
            print("Installing synapseclient...")
            subprocess.run(["pip", "install", "synapseclient"], check=True)
            print("✓ synapseclient installed successfully")
        except subprocess.CalledProcessError as e:
            return {
                "success": False,
                "error": f"Failed to install synapseclient: {e}",
                "suggestion": "Please install manually: pip install synapseclient",
            }

    # Ensure entity_ids is a list
    if isinstance(entity_ids, str):
        entity_ids = [entity_ids]

    # Validate that multiple IDs are only used with file entity type
    if len(entity_ids) > 1 and entity_type != "file":
        return {
            "success": False,
            "error": f"Multiple entity IDs are only supported for entity_type='file'. "
            f"For entity_type='{entity_type}', only a single entity_id is supported.",
            "suggestion": "Use a single entity_id string instead of a list, or change entity_type to 'file'",
        }

    # Validate that recursive is only used with folder entity type
    if recursive and entity_type != "folder":
        return {
            "success": False,
            "error": f"recursive=True is only valid for entity_type='folder'. "
            f"For entity_type='{entity_type}', recursive should be False.",
            "suggestion": "Set recursive=False, or change entity_type to 'folder' if appropriate",
        }

    # Create download directory if it doesn't exist
    os.makedirs(download_location, exist_ok=True)

    results = []
    errors = []

    for entity_id in entity_ids:
        try:
            # Build synapse download command with authentication
            if entity_type == "dataset":
                # For datasets, use query syntax to download the actual files
                cmd = [
                    "synapse",
                    "-p",
                    synapse_token,
                    "get",
                    "-q",
                    f"select * from {entity_id}",
                    "--downloadLocation",
                    download_location,
                ]
            else:
                # For files, folders, projects, use direct ID
                cmd = ["synapse", "-p", synapse_token, "get", entity_id, "--downloadLocation", download_location]

            # Add recursive flag only for folders (validation above ensures recursive is only True for folders)
            if entity_type == "folder" and recursive:
                cmd.append("-r")

            if follow_link:
                cmd.append("--followLink")

            # Execute download
            result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=timeout)

            results.append(
                {
                    "entity_id": entity_id,
                    "success": True,
                    "stdout": result.stdout,
                    "download_location": download_location,
                }
            )

        except subprocess.CalledProcessError as e:
            error_msg = f"Failed to download {entity_id}: {e.stderr if e.stderr else str(e)}"
            errors.append(error_msg)
            results.append({"entity_id": entity_id, "success": False, "error": error_msg})
        except subprocess.TimeoutExpired:
            error_msg = f"Download timeout for {entity_id} (>{timeout} seconds)"
            errors.append(error_msg)
            results.append({"entity_id": entity_id, "success": False, "error": error_msg})

    # Summary
    successful_downloads = [r for r in results if r["success"]]
    failed_downloads = [r for r in results if not r["success"]]

    return {
        "success": len(failed_downloads) == 0,
        "total_requested": len(entity_ids),
        "successful": len(successful_downloads),
        "failed": len(failed_downloads),
        "download_location": download_location,
        "results": results,
        "errors": errors if errors else None,
    }
