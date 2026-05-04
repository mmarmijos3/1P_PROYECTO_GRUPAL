package Main;

/**
 *
 * @author Manfred Armijos
 */
import java.util.Random;

/**
 * Representa una capa de la red neuronal.
 * Almacena pesos, sesgos y resultados intermedios del forward pass.
 */
public class Capa {

    public Matrix W;   // pesos       (entradas × neuronas)
    public Matrix b;   // sesgos      (1 × neuronas)

    // Valores intermedios guardados para backpropagation
    public Matrix A_prev; // entrada de esta capa
    public Matrix Z;      // suma ponderada = A_prev · W + b
    public Matrix A;      // activación = sigmoid(Z) o identidad si es capa de salida

    private final boolean esSalida;

    // ── Constructor privado ───────────────────────────────────────────────────
    private Capa(Matrix W, Matrix b, boolean esSalida) {
        this.W = W;
        this.b = b;
        this.esSalida = esSalida;
    }

    // ── Método fábrica ────────────────────────────────────────────────────────

    /**
     * Crea una capa con pesos y sesgos aleatorios.
     *
     * @param entradas  número de entradas (neuronas de capa anterior)
     * @param neuronas  número de neuronas de esta capa
     * @param rng       generador aleatorio
     * @param esSalida  true si es la capa de salida (usa identidad, no sigmoide)
     */
    public static Capa crear(int entradas, int neuronas, Random rng, boolean esSalida) {
        // Inicialización con escala pequeña para evitar saturación
        Matrix W = Matrix.random(entradas, neuronas, rng).scale(0.1);
        Matrix b = Matrix.zeros(1, neuronas);
        return new Capa(W, b, esSalida);
    }

    // ── Forward pass ──────────────────────────────────────────────────────────

    /**
     * Propaga la entrada hacia adelante.
     *
     * @param entrada Matrix 1×entradas
     * @return activación de esta capa
     */
    public Matrix forward(Matrix entrada) {
        this.A_prev = entrada;
        this.Z = entrada.multiply(W).add(b);
        // Capa de salida: retorna logits (softmax se aplica en RedNeuronal)
        // Capa oculta: aplica función sigmoide elemento a elemento
        this.A = esSalida
                ? Z
                : Z.apply(x -> 1.0 / (1.0 + Math.exp(-x)));
        return this.A;
    }

    public boolean esSalida() { return esSalida; }

    @Override
    public String toString() {
        return "Capa[" + W.rows + "→" + W.cols + (esSalida ? ", salida" : "") + "]";
    }
}

