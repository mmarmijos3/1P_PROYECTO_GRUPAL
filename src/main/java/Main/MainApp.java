
package Main;

/**
 *
 * @author Manfred Armijos
 */
import javax.swing.*;
import javax.swing.border.EmptyBorder;
import java.awt.*;
import java.io.IOException;
import java.util.List;

/**
 * Punto de entrada de la aplicación.
 *
 * Flujo:
 * 1. Intenta cargar mnist_train.csv (5000 muestras);
 * 2. Intenta cargar mnist_test.csv (1000 muestras);
 * 3. Crea RedNeuronal 784 → 25 → 10.
 * 4. Entrena 100 épocas, lr = 0.1.
 * 5. Muestra precisión y 10 predicciones en consola.
 * 6. Lanza la ventana Swing de dibujo.
 */
public class MainApp {

    // ── Colores del tema oscuro ───────────────────────────────────────────────
    private static final Color BG_DARK = new Color(18, 18, 30);
    private static final Color BG_PANEL = new Color(28, 28, 45);
    private static final Color ACCENT = new Color(99, 102, 241); 
    private static final Color ACCENT2 = new Color(139, 92, 246);
    private static final Color ORANGE = new Color(0xFF, 0x66, 0x00); // naranja #FF6600
    private static final Color BTN_RED = new Color(239, 68, 68);
    private static final Color BTN_AMBER = new Color(245, 158, 11);
    private static final Color TEXT_WHITE = new Color(248, 250, 252);
    private static final Color TEXT_GRAY = new Color(148, 163, 184);

    // ── main ──────────────────────────────────────────────────────────────────

    public static void main(String[] args) {

        // ── 1. Cargar / generar datos ──────────────────────────────────────
        System.out.println("═══════════════════════════════════════════════");
        System.out.println("   Reconocimiento de Dígitos Manuscritos — ESPE");
        System.out.println("═══════════════════════════════════════════════");

        List<Matrix[]> trainData, testData;

        trainData = cargarDatos("mnist_train.csv", 50,
                "Cargando datos de entrenamiento MNIST...",
                "  [OK] Datos MNIST cargados.",
                "  [!] mnist_train.csv no encontrado..."
                );

        testData = cargarDatos("mnist_test.csv", 10,
                "Cargando datos de prueba MNIST...",
                "  [OK] Datos de prueba cargados.",
                "  [!] mnist_test.csv no encontrado.");

        if (testData == null)
            testData = trainData;

        List<Matrix> Xtrain = Util.extraerX(trainData);
        List<Matrix> Ytrain = Util.extraerY(trainData);
        List<Matrix> Xtest = Util.extraerX(testData);
        List<Matrix> Ytest = Util.extraerY(testData);

        System.out.println("\nMuestras de entrenamiento : " + Xtrain.size());
        System.out.println("Muestras de prueba        : " + Xtest.size());

        // ── 2. Crear y entrenar la red ─────────────────────────────────────
        // 64 neuronas ocultas: mayor capacidad para distinguir dígitos similares (1, 7)
        System.out.println("\nArquitectura: 784 -> 64 (sigmoide) -> 10 (softmax)\n");
        RedNeuronal red = new RedNeuronal(784, new int[] { 64, 10 });

        long t0 = System.currentTimeMillis();
        red.entrenar(Xtrain, Ytrain, 100, 0.1);
        long elapsed = System.currentTimeMillis() - t0;

        System.out.printf("%nEntrenamiento completado en %.2f s%n", elapsed / 1000.0);

        // ── 3. Evaluar precisión ───────────────────────────────────────────
        double precision = red.evaluar(Xtest, Ytest);
        System.out.printf("Precisión sobre el conjunto de prueba: %.2f%%%n%n",
                precision * 100);

        // ── 4. Mostrar 10 predicciones de ejemplo ──────────────────────────
        System.out.println("── Ejemplos de predicción ──────────────────────");
        for (int k = 0; k < Math.min(10, Xtest.size()); k++) {
            int pred = red.predecir(Xtest.get(k));
            int real = indiceMax(Ytest.get(k));
            String marca = pred == real ? "[OK]" : "[X]";
            System.out.printf("  Muestra %2d -> Predicho: %d | Real: %d  %s%n",
                    k + 1, pred, real, marca);
        }
        System.out.println("───────────────────────────────────────────────");

        // ── 5. Lanzar GUI ──────────────────────────────────────────────────
        final RedNeuronal redFinal = red;
        final double precisionFinal = precision;
        SwingUtilities.invokeLater(() -> construirGUI(redFinal, precisionFinal));
    }

    // ── Carga de datos ────────────────────────────────────────────────────────

    private static List<Matrix[]> cargarDatos(
            String archivo, int limite,
            String msgCargando, String msgOk, String msgFallo) {

        System.out.print(msgCargando);
        try {
            List<Matrix[]> datos = Util.cargarMNIST(archivo, limite);
            if (!datos.isEmpty()) {
                System.out.println("\n" + msgOk);
                return datos;
            }
        } catch (IOException ignored) {
        }

        System.out.println("\n" + msgFallo);
        return null;
    }

    // ── Construcción de la GUI ────────────────────────────────────────────────

    private static void construirGUI(RedNeuronal red, double precision) {
        JFrame frame = new JFrame("Reconocimiento de Dígitos — ESPE");
        frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        frame.getContentPane().setBackground(BG_DARK);
        frame.setLayout(new BorderLayout(10, 10));

        // ── Panel NORTE: resultado ─────────────────────────────────────────
        JPanel norte = new JPanel(new BorderLayout(0, 4));
        norte.setBackground(BG_DARK);
        norte.setBorder(new EmptyBorder(16, 16, 4, 16));

        JLabel titulo = new JLabel("Reconocedor de Digitos Manuscritos", SwingConstants.CENTER);
        titulo.setFont(new Font("Segoe UI", Font.BOLD, 18));
        titulo.setForeground(ORANGE); // naranja personal #FF6600

        // ── Autores ────────────────────────────────────────────────────────
        JLabel lblAutores = new JLabel(
                "ManArm",
                SwingConstants.CENTER);
        lblAutores.setFont(new Font("Segoe UI", Font.ITALIC, 11));
        lblAutores.setForeground(TEXT_GRAY);

        JLabel lblPrecision = new JLabel(
                String.format("Precisión del modelo: %.1f%%", precision * 100),
                SwingConstants.CENTER);
        lblPrecision.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        lblPrecision.setForeground(TEXT_GRAY);

        JLabel lblResultado = new JLabel("Dibuja un dígito y presiona Reconocer",
                SwingConstants.CENTER);
        lblResultado.setFont(new Font("Segoe UI", Font.BOLD, 28));
        lblResultado.setForeground(ACCENT2);
        lblResultado.setBorder(new EmptyBorder(8, 0, 0, 0));

        JPanel northTop = new JPanel(new BorderLayout(0, 2));
        northTop.setBackground(BG_DARK);
        northTop.add(titulo, BorderLayout.NORTH);
        northTop.add(lblAutores, BorderLayout.SOUTH);

        norte.add(northTop, BorderLayout.NORTH);
        norte.add(lblPrecision, BorderLayout.CENTER);
        norte.add(lblResultado, BorderLayout.SOUTH);

        // ── Panel CENTRO: lienzo ──────────────────────────────────────────
        LienzoDibujo lienzo = new LienzoDibujo();
        JPanel centroWrap = new JPanel(new GridBagLayout());
        centroWrap.setBackground(BG_DARK);
        centroWrap.add(lienzo);

        // ── Panel SUR: botones ────────────────────────────────────────────
        JPanel sur = new JPanel(new FlowLayout(FlowLayout.CENTER, 14, 12));
        sur.setBackground(BG_PANEL);
        sur.setBorder(BorderFactory.createMatteBorder(1, 0, 0, 0,
                new Color(60, 60, 90)));

        JButton btnReconocer = crearBoton("Reconocer", ACCENT);
        JButton btnLimpiar = crearBoton("Limpiar", BTN_RED);
        JButton btnDeshacer = crearBoton("Deshacer", BTN_AMBER);

        // ── Panel derecho: barra de probabilidades ─────────────────────────
        JPanel panelProbs = new JPanel();
        panelProbs.setLayout(new BoxLayout(panelProbs, BoxLayout.Y_AXIS));
        panelProbs.setBackground(BG_PANEL);
        panelProbs.setBorder(BorderFactory.createCompoundBorder(
                BorderFactory.createMatteBorder(0, 1, 0, 0, new Color(60, 60, 90)),
                new EmptyBorder(12, 14, 12, 14)));

        JLabel lblProbs = new JLabel("Probabilidades");
        lblProbs.setFont(new Font("Segoe UI", Font.BOLD, 13));
        lblProbs.setForeground(TEXT_GRAY);
        lblProbs.setAlignmentX(Component.LEFT_ALIGNMENT);
        panelProbs.add(lblProbs);
        panelProbs.add(Box.createVerticalStrut(8));

        JProgressBar[] barras = new JProgressBar[10];
        JLabel[] labsD = new JLabel[10];
        for (int d = 0; d < 10; d++) {
            JPanel fila = new JPanel(new BorderLayout(6, 0));
            fila.setBackground(BG_PANEL);
            fila.setMaximumSize(new Dimension(180, 22));
            fila.setAlignmentX(Component.LEFT_ALIGNMENT);

            labsD[d] = new JLabel(String.valueOf(d));
            labsD[d].setFont(new Font("Segoe UI", Font.BOLD, 12));
            labsD[d].setForeground(TEXT_GRAY);
            labsD[d].setPreferredSize(new Dimension(14, 18));

            barras[d] = new JProgressBar(0, 100);
            barras[d].setValue(0);
            barras[d].setBackground(new Color(40, 40, 60));
            barras[d].setForeground(ACCENT);
            barras[d].setStringPainted(false);
            barras[d].setPreferredSize(new Dimension(130, 16));

            fila.add(labsD[d], BorderLayout.WEST);
            fila.add(barras[d], BorderLayout.CENTER);
            panelProbs.add(fila);
            panelProbs.add(Box.createVerticalStrut(4));
        }

        // ── Acciones de botones ────────────────────────────────────────────
        btnReconocer.addActionListener(e -> {
            if (lienzo.estaVacio()) {
                lblResultado.setText("¡Dibuja algo primero!");
                lblResultado.setForeground(BTN_AMBER);
                return;
            }
            Matrix entrada = lienzo.obtenerMatriz();
            long t1 = System.currentTimeMillis();
            RedNeuronal.PredResult res = red.predecirConProbs(entrada);
            long ms = System.currentTimeMillis() - t1;

            lblResultado.setText("Digito reconocido: " + res.clase +
                    "  (" + ms + " ms)");
            lblResultado.setForeground(ORANGE); // naranja para el resultado

            // Actualizar barras de probabilidad
            for (int d = 0; d < 10; d++) {
                int pct = (int) Math.round(res.probabilidades.get(0, d) * 100);
                barras[d].setValue(pct);
                barras[d].setForeground(d == res.clase ? ORANGE : ACCENT); // barra ganadora en naranja
                labsD[d].setForeground(d == res.clase ? ORANGE : TEXT_GRAY);
            }
        });

        btnLimpiar.addActionListener(e -> {
            lienzo.limpiar();
            lblResultado.setText("Dibuja un digito y presiona Reconocer");
            lblResultado.setForeground(ACCENT2);
            for (JProgressBar b : barras)
                b.setValue(0);
            for (JLabel l : labsD)
                l.setForeground(TEXT_GRAY);
        });

        btnDeshacer.addActionListener(e -> lienzo.deshacer());

        sur.add(btnReconocer);
        sur.add(btnLimpiar);
        sur.add(btnDeshacer);

        // ── Ensamblar layout ───────────────────────────────────────────────
        frame.add(norte, BorderLayout.NORTH);
        frame.add(centroWrap, BorderLayout.CENTER);
        frame.add(sur, BorderLayout.SOUTH);
        frame.add(panelProbs, BorderLayout.EAST);

        frame.pack();
        frame.setMinimumSize(new Dimension(560, 480));
        frame.setLocationRelativeTo(null);
        frame.setVisible(true);
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    private static JButton crearBoton(String texto, Color color) {
        JButton btn = new JButton(texto);
        btn.setFont(new Font("Segoe UI", Font.BOLD, 13));
        btn.setBackground(color);
        btn.setForeground(Color.WHITE);
        btn.setFocusPainted(false);
        btn.setBorderPainted(false);
        btn.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        btn.setPreferredSize(new Dimension(140, 40));

        // Efecto hover
        btn.addMouseListener(new java.awt.event.MouseAdapter() {
            final Color original = color;

            @Override
            public void mouseEntered(java.awt.event.MouseEvent e) {
                btn.setBackground(original.brighter());
            }

            @Override
            public void mouseExited(java.awt.event.MouseEvent e) {
                btn.setBackground(original);
            }
        });
        return btn;
    }

    private static int indiceMax(Matrix m) {
        int idx = 0;
        for (int j = 1; j < m.cols; j++)
            if (m.get(0, j) > m.get(0, idx))
                idx = j;
        return idx;
    }
}
