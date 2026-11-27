import os
import shutil
import chess
import chess.engine


def get_best_chess_move(fen: str) -> str:
    """Finds the guaranteed winning move from a FEN chess position using Stockfish (in algebraic notation).

    Args:
        fen: Valid FEN string representing the board position and whose turn it is ('w' or 'b').
    """
    engine_path = shutil.which("stockfish") or "/usr/games/stockfish"
    if not engine_path or not os.path.exists(engine_path):
        return "Error: Stockfish binary not found. Install Stockfish or add it to PATH."

    try:
        board = chess.Board(fen.strip())
        with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
            result = engine.play(board, chess.engine.Limit(time=1.0))
            return board.san(result.move)
    except Exception as e:
        return f"Chess engine error for FEN '{fen}': {e}"
