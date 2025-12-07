import heapq
import time
import math
import random
from collections import deque


# Estado Objetivo padrão:
# 1 2 3
# 4 5 6
# 7 8 0 (0 é o espaço vazio)
GOAL_STATE = (
    (1, 2, 3),
    (4, 5, 6),
    (7, 8, 0)
)

class PuzzleNode:
    def __init__(self, state, parent=None, move=None, g=0, h=0):
        self.state = state
        self.parent = parent
        self.move = move
        self.g = g  # Custo do caminho até aqui (custo real)
        self.h = h  # Custo heurístico estimado até o objetivo
        self.f = g + h # Custo total (usado no A*)

    # Método para comparação na fila de prioridade (heapq)
    # Se os valores de f forem iguais, o Python tentará comparar os nós
    def __lt__(self, other):
        return self.f < other.f

    def get_blank_pos(self):
        """Encontra a coordenada (linha, coluna) do espaco vazio (0)"""
        for r in range(3):
            for c in range(3):
                if self.state[r][c] == 0:
                    return r, c
        return None

    def get_neighbors(self):
        """Gera os estados vizinhos possiveis movendo o espaco vazio"""
        neighbors = []
        r, c = self.get_blank_pos()
        # Movimentos possíveis: Cima, Baixo, Esquerda, Direita
        moves = [('Cima', -1, 0), ('Baixo', 1, 0), ('Esquerda', 0, -1), ('Direita', 0, 1)]

        for move_name, dr, dc in moves:
            nr, nc = r + dr, c + dc
            # Verifica se a nova posição está dentro do tabuleiro 3x3
            if 0 <= nr < 3 and 0 <= nc < 3:
                # Cria uma cópia mutável do estado para realizar a troca
                new_state_list = [list(row) for row in self.state]
                # Troca o 0 com a peça vizinha
                new_state_list[r][c], new_state_list[nr][nc] = new_state_list[nr][nc], new_state_list[r][c]
                # Converte de volta para tupla (imutável, necessária para sets e dicionários)
                new_state = tuple(tuple(row) for row in new_state_list)
                neighbors.append((new_state, move_name))
        return neighbors

# --- HEURÍSTICAS (Requisito: 3 diferentes) ---

def heuristic_manhattan(state):
    """
    Heuristica 1: Distancia de Manhattan
    Soma das distancias verticais e horizontais de cada peca ate sua posicao correta.
    """
    distance = 0
    for r in range(3):
        for c in range(3):
            val = state[r][c]
            if val != 0: # Ignora o espaço vazio
                # Calcula onde o valor deveria estar no estado objetivo
                target_r = (val - 1) // 3
                target_c = (val - 1) % 3
                distance += abs(r - target_r) + abs(c - target_c)
    return distance

def heuristic_misplaced(state):
    """
    Heuristica 2: Pecas fora do lugar
    Conta quantas pecas nao estao na posicao correta (Hamming Distance).
    """
    count = 0
    for r in range(3):
        for c in range(3):
            val = state[r][c]
            if val != 0: 
                target_val = GOAL_STATE[r][c]
                if val != target_val:
                    count += 1
    return count

def heuristic_euclidean(state):
    """
    Heuristica 3: Distancia Euclidiana
    Soma das distancias em linha reta de cada peca ate sua posicao correta.
    """
    distance = 0
    for r in range(3):
        for c in range(3):
            val = state[r][c]
            if val != 0:
                target_r = (val - 1) // 3
                target_c = (val - 1) % 3
                # Teorema de Pitágoras
                distance += math.sqrt((r - target_r)**2 + (c - target_c)**2)
    return distance

# --- ALGORITMOS DE BUSCA ---

def solve_bfs(start_state):
    """Busca em Largura (Breadth-First Search)"""
    start_node = PuzzleNode(start_state)
    if start_state == GOAL_STATE:
        return start_node, 0

    # Fila FIFO para BFS
    frontier = deque([start_node])
    explored = {start_state}
    nodes_visited = 0

    while frontier:
        current_node = frontier.popleft()
        nodes_visited += 1

        if current_node.state == GOAL_STATE:
            return current_node, nodes_visited

        for neighbor_state, move in current_node.get_neighbors():
            if neighbor_state not in explored:
                explored.add(neighbor_state)
                child = PuzzleNode(neighbor_state, current_node, move)
                frontier.append(child)
    
    return None, nodes_visited

def solve_astar(start_state, heuristic_func):
    """Algoritmo A* (A-Star) - Obrigatorio"""
    start_h = heuristic_func(start_state)
    start_node = PuzzleNode(start_state, g=0, h=start_h)
    
    frontier = [] # Min-Heap (Fila de Prioridade)
    heapq.heappush(frontier, start_node)
    
    # Dicionário para rastrear o menor custo 'g' encontrado para cada estado
    g_costs = {start_state: 0}
    nodes_visited = 0

    while frontier:
        # Remove o nó com menor f (f = g + h)
        current_node = heapq.heappop(frontier)
        nodes_visited += 1

        if current_node.state == GOAL_STATE:
            return current_node, nodes_visited

        for neighbor_state, move in current_node.get_neighbors():
            new_g = current_node.g + 1
            
            # Se encontramos um estado novo ou um caminho mais barato para um estado já visto
            if neighbor_state not in g_costs or new_g < g_costs[neighbor_state]:
                g_costs[neighbor_state] = new_g
                h = heuristic_func(neighbor_state)
                child = PuzzleNode(neighbor_state, current_node, move, g=new_g, h=h)
                heapq.heappush(frontier, child)
                
    return None, nodes_visited

def solve_greedy(start_state, heuristic_func):
    """Busca Gulosa (Greedy Best-First Search)"""
    # Na busca gulosa, f(n) = h(n). O custo g(n) é ignorado na priorização.
    start_h = heuristic_func(start_state)
    start_node = PuzzleNode(start_state, h=start_h)
    start_node.f = start_h # Força f ser igual a h
    
    frontier = []
    heapq.heappush(frontier, start_node)
    explored = {start_state}
    nodes_visited = 0

    while frontier:
        current_node = heapq.heappop(frontier)
        nodes_visited += 1

        if current_node.state == GOAL_STATE:
            return current_node, nodes_visited

        for neighbor_state, move in current_node.get_neighbors():
            if neighbor_state not in explored:
                explored.add(neighbor_state)
                h = heuristic_func(neighbor_state)
                child = PuzzleNode(neighbor_state, current_node, move, h=h)
                child.f = h # Garante prioridade apenas pela heurística
                heapq.heappush(frontier, child)

    return None, nodes_visited

# --- FUNÇÕES AUXILIARES E INTERFACE ---

def reconstruct_path(node):
    """Reconstroi o caminho (sequencia de movimentos) do objetivo ate o inicio"""
    path = []
    current = node
    while current.parent:
        path.append(current.move)
        current = current.parent
    return path[::-1] # Inverte a lista para ordem Início -> Fim

def print_board(state):
    print("-------")
    for row in state:
        # Formatação para substituir 0 por espaço vazio visualmente, se desejar
        row_str = " | ".join(str(x) if x != 0 else " " for x in row)
        print(f" {row_str} ")
    print("-------")

def get_user_state():
    print("\nDigite o estado inicial (use 0 para o espaço vazio).")
    print("O formato deve ser 9 números separados por espaço.")
    print("Exemplo de entrada: 1 2 3 4 5 6 0 7 8")
    try:
        raw_input = input("Entrada: ").strip()
        nums = list(map(int, raw_input.split()))
        
        # Validações básicas
        if len(nums) != 9:
            raise ValueError("Deve conter exatamente 9 numeros.")
        if sorted(nums) != list(range(9)):
            raise ValueError("Deve conter os numeros de 0 a 8 sem repeticao.")
        
        # Converte lista plana para tupla de tuplas (matriz 3x3 imutável)
        state = (
            tuple(nums[0:3]),
            tuple(nums[3:6]),
            tuple(nums[6:9])
        )
        return state
    except ValueError as e:
        print(f"Erro na entrada: {e}")
        print("Usando estado padrao de teste (facil).")
        return ((1, 2, 3), (4, 5, 6), (0, 7, 8))
    except Exception:
        print("Erro desconhecido. Usando estado padrao.")
        return ((1, 2, 3), (4, 5, 6), (0, 7, 8))

def main():
    print("=== SOLUCIONADOR DE 8-PUZZLE - IA ===")
    
    # 1. Seleção do Estado Inicial
    print("Escolha o modo de inicializacao:")
    print(" [M] Manual (Digitar o tabuleiro)")
    print(" [A] Aleatorio (Gerado pelo computador)")
    choice = input("Opcao: ").upper()
    
    if choice == 'M':
        start_state = get_user_state()
    else:
        # Gera estado aleatório válido fazendo movimentos aleatórios a partir do fim
        # Isso evita o problema de estados insolúveis
        print("Gerando estado aleatorio (embaralhando)...")
        curr = PuzzleNode(GOAL_STATE)
        # 25 movimentos aleatórios para embaralhar
        for _ in range(25):
            neighbors = curr.get_neighbors()
            next_state, _ = random.choice(neighbors)
            curr = PuzzleNode(next_state)
        start_state = curr.state

    print("\n--- Estado Inicial ---")
    print_board(start_state)

    while True:
        print("\n=== MENU DE METODOS DE BUSCA ===")
        print("1. A* (A-Star) - Heuristica: Distancia Manhattan")
        print("2. A* (A-Star) - Heuristica: Pecas Fora do Lugar")
        print("3. A* (A-Star) - Heuristica: Distancia Euclidiana")
        print("4. Busca em Largura (BFS)")
        print("5. Busca Gulosa (Greedy) - Heuristica: Manhattan")
        print("0. Sair")
        
        opt = input("Selecione o algoritmo: ")
        
        if opt == '0':
            print("Encerrando...")
            break
        
        # Variáveis para armazenar resultados
        start_time = time.time()
        final_node = None
        visited_count = 0
        method_name = ""

        # Execução do método escolhido
        if opt == '1':
            method_name = "A* (Manhattan)"
            final_node, visited_count = solve_astar(start_state, heuristic_manhattan)
        elif opt == '2':
            method_name = "A* (Pecas Fora)"
            final_node, visited_count = solve_astar(start_state, heuristic_misplaced)
        elif opt == '3':
            method_name = "A* (Euclidiana)"
            final_node, visited_count = solve_astar(start_state, heuristic_euclidean)
        elif opt == '4':
            method_name = "Busca em Largura (BFS)"
            final_node, visited_count = solve_bfs(start_state)
        elif opt == '5':
            method_name = "Busca Gulosa (Manhattan)"
            final_node, visited_count = solve_greedy(start_state, heuristic_manhattan)
        else:
            print("Opção invalida, tente novamente.")
            continue

        end_time = time.time()
        elapsed_time = end_time - start_time
        
        # Exibição dos Resultados
        if final_node:
            path = reconstruct_path(final_node)
            print(f"\n>>> RESULTADOS PARA: {method_name} <<<")
            print(f"Tempo de execucao:      {elapsed_time:.6f} segundos")
            print(f"Nos visitados (custo):  {visited_count}")
            print(f"Profundidade da solucao: {len(path)}")
            print(f"Caminho encontrado:      {path}")
            
            # Opção de visualização passo a passo se o caminho não for gigante
            if len(path) <= 30:
                print("\nDeseja visualizar o passo a passo no tabuleiro? (S/N)")
                if input().upper() == 'S':
                    curr_node = PuzzleNode(start_state)
                    print("\n--- INÍCIO ---")
                    print_board(curr_node.state)
                    
                    step = 1
                    for move in path:
                        print(f"Passo {step}: {move}")
                        # Encontra o próximo estado baseado no movimento
                        for n_state, n_move in curr_node.get_neighbors():
                            if n_move == move:
                                curr_node = PuzzleNode(n_state)
                                print_board(curr_node.state)
                                break
                        step += 1
            else:
                print("\n(Caminho muito longo para visualizacao passo a passo automatica)")
        else:
            print("\n[!] Nao foi encontrada solucao ou o algoritmo foi interrompido.")

if __name__ == "__main__":
    main()