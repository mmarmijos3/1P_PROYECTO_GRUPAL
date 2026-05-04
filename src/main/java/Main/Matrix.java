
package Main;

/**
 *
 * @author Manfred Armijos
 */
import java.util.Random;
import java.util.function.Function;

/**
 * TDA Matrix: abstracción de una matriz matemática de tamaño fijo.
 * Provee operaciones de álgebra lineal necesarias para redes neuronales.
 */
public class Matrix {

    private double[][] data;
    public final int rows;
    public final int cols;

    // ── Constructor base ──────────────────────────────────────────────────────
    public Matrix(int rows, int cols) {
        this.rows = rows;
        this.cols = cols;
        this.data = new double[rows][cols];
    }

    // ── Métodos fábrica ───────────────────────────────────────────────────────

    /** Inicializa con valores aleatorios en [-1, 1]. */
    public static Matrix random(int rows, int cols, Random rng) {
        Matrix m = new Matrix(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                m.data[i][j] = rng.nextDouble() * 2.0 - 1.0;
        return m;
    }

    /** Matriz de ceros. */
    public static Matrix zeros(int rows, int cols) {
        return new Matrix(rows, cols); // Java ya inicializa en 0
    }

    /** Crea una Matrix a partir de un arreglo 1D (se interpreta como 1×n). */
    public static Matrix fromArray(double[] arr) {
        Matrix m = new Matrix(1, arr.length);
        for (int j = 0; j < arr.length; j++)
            m.data[0][j] = arr[j];
        return m;
    }

    // ── Acceso a datos ────────────────────────────────────────────────────────

    public double get(int i, int j) { return data[i][j]; }
    public void   set(int i, int j, double v) { data[i][j] = v; }

    // ── Operaciones matriciales ───────────────────────────────────────────────

    /** Producto matricial estándar — O(n³). */
    public Matrix multiply(Matrix other) {
        if (this.cols != other.rows)
            throw new IllegalArgumentException(
                "Dimensiones incompatibles: (" + rows + "×" + cols +
                ") · (" + other.rows + "×" + other.cols + ")");
        Matrix result = new Matrix(this.rows, other.cols);
        for (int i = 0; i < this.rows; i++)
            for (int k = 0; k < this.cols; k++)
                if (this.data[i][k] != 0.0)
                    for (int j = 0; j < other.cols; j++)
                        result.data[i][j] += this.data[i][k] * other.data[k][j];
        return result;
    }

    /** Suma elemento a elemento — O(n²). */
    public Matrix add(Matrix other) {
        checkSameDims(other, "add");
        Matrix result = new Matrix(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result.data[i][j] = this.data[i][j] + other.data[i][j];
        return result;
    }

    /** Resta elemento a elemento — O(n²). */
    public Matrix subtract(Matrix other) {
        checkSameDims(other, "subtract");
        Matrix result = new Matrix(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result.data[i][j] = this.data[i][j] - other.data[i][j];
        return result;
    }

    /** Producto Hadamard (elemento a elemento) — O(n²). */
    public Matrix elementWiseMultiply(Matrix other) {
        checkSameDims(other, "elementWiseMultiply");
        Matrix result = new Matrix(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result.data[i][j] = this.data[i][j] * other.data[i][j];
        return result;
    }

    /** Escala todos los elementos por un escalar. */
    public Matrix scale(double scalar) {
        Matrix result = new Matrix(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result.data[i][j] = this.data[i][j] * scalar;
        return result;
    }

    /** Matriz transpuesta — O(n²). */
    public Matrix transpose() {
        Matrix result = new Matrix(cols, rows);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result.data[j][i] = this.data[i][j];
        return result;
    }

    /** Aplica una función a cada elemento, retorna nueva matriz — O(n²). */
    public Matrix apply(Function<Double, Double> f) {
        Matrix result = new Matrix(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result.data[i][j] = f.apply(this.data[i][j]);
        return result;
    }

    /** Suma todas las filas en una sola fila (1×cols) — O(n²). */
    public Matrix sumRows() {
        Matrix result = new Matrix(1, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result.data[0][j] += this.data[i][j];
        return result;
    }

    /** Copia profunda de esta matrix. */
    public Matrix copy() {
        Matrix c = new Matrix(rows, cols);
        for (int i = 0; i < rows; i++)
            c.data[i] = this.data[i].clone();
        return c;
    }

    // ── Utilidades ────────────────────────────────────────────────────────────

    private void checkSameDims(Matrix other, String op) {
        if (this.rows != other.rows || this.cols != other.cols)
            throw new IllegalArgumentException(
                op + ": dimensiones distintas (" + rows + "×" + cols +
                ") vs (" + other.rows + "×" + other.cols + ")");
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        sb.append("Matrix[").append(rows).append("×").append(cols).append("]:\n");
        for (int i = 0; i < rows; i++) {
            sb.append("  [");
            for (int j = 0; j < cols; j++) {
                if (j > 0) sb.append(", ");
                sb.append(String.format("%.4f", data[i][j]));
            }
            sb.append("]\n");
        }
        return sb.toString();
    }
}
