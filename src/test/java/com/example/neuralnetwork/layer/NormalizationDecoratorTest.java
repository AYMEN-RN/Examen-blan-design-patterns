package com.example.neuralnetwork.layer;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * {@link NormalizationDecorator} : norme L2, signe, vecteur nul, valeurs non
 * finies, reecriture dans les neurones (propagation aval).
 */
class NormalizationDecoratorTest {

    private static HiddenLayer hiddenWithBiases(double... biases) {
        HiddenLayer hidden = new HiddenLayer("h", biases.length);
        for (int i = 0; i < biases.length; i++) {
            hidden.neurons().get(i).setBias(biases[i]);
        }
        return hidden;
    }

    private static double norm(double[] values) {
        double sum = 0.0;
        for (double v : values) {
            sum += v * v;
        }
        return Math.sqrt(sum);
    }

    @Test
    void normalizesToUnitL2Norm() {
        NormalizationDecorator decorator = new NormalizationDecorator(hiddenWithBiases(3.0, 4.0));

        double[] out = decorator.forward();

        assertArrayEquals(new double[]{0.6, 0.8}, out, 1e-12);
        assertEquals(1.0, norm(out), 1e-12);
    }

    @Test
    void preservesDirectionAndSign() {
        NormalizationDecorator decorator = new NormalizationDecorator(hiddenWithBiases(-3.0, 4.0));

        double[] out = decorator.forward();

        assertArrayEquals(new double[]{-0.6, 0.8}, out, 1e-12);
        assertEquals(1.0, norm(out), 1e-12);
    }

    @Test
    void zeroVectorStaysZeroWithoutNaN() {
        NormalizationDecorator decorator = new NormalizationDecorator(hiddenWithBiases(0.0, 0.0, 0.0));

        double[] out = decorator.forward();

        assertArrayEquals(new double[]{0.0, 0.0, 0.0}, out, 0.0);
        for (double v : out) {
            assertTrue(Double.isFinite(v));
        }
    }

    @Test
    void writesNormalizedValuesBackToNeurons() {
        HiddenLayer hidden = hiddenWithBiases(3.0, 4.0);
        NormalizationDecorator decorator = new NormalizationDecorator(hidden);

        decorator.forward();

        assertArrayEquals(new double[]{0.6, 0.8}, hidden.outputs(), 1e-12);
        assertEquals(0.6, hidden.neurons().get(0).output(), 1e-12);
        assertEquals(0.8, hidden.neurons().get(1).output(), 1e-12);
    }

    @Test
    void normalizationIsIdempotent() {
        NormalizationDecorator decorator = new NormalizationDecorator(hiddenWithBiases(3.0, 4.0));

        double[] first = decorator.forward();
        double[] second = decorator.forward();

        assertArrayEquals(first, second, 1e-12);
        assertEquals(1.0, norm(second), 1e-12);
    }

    @Test
    void rejectsNonFiniteOutputs() {
        HiddenLayer infinite = hiddenWithBiases(Double.POSITIVE_INFINITY);
        IllegalStateException ex = assertThrows(IllegalStateException.class,
                () -> new NormalizationDecorator(infinite).forward());
        assertTrue(ex.getMessage().contains("non finie"), ex.getMessage());

        HiddenLayer nan = hiddenWithBiases(Double.NaN);
        assertThrows(IllegalStateException.class, () -> new NormalizationDecorator(nan).forward());
    }

    @Test
    void worksOnInputLayerAndWritesInputsBack() {
        InputLayer input = new InputLayer("in", 2);
        input.setInputs(new double[]{3.0, 4.0});
        NormalizationDecorator decorator = new NormalizationDecorator(input);

        double[] out = decorator.forward();

        assertArrayEquals(new double[]{0.6, 0.8}, out, 1e-12);
        assertArrayEquals(new double[]{0.6, 0.8}, input.outputs(), 1e-12);
    }

    @Test
    void metadataAndNeuronsAreDelegated() {
        HiddenLayer hidden = hiddenWithBiases(1.0, 2.0);
        NormalizationDecorator decorator = new NormalizationDecorator(hidden);

        assertEquals("h", decorator.name());
        assertEquals(2, decorator.size());
        assertSame(hidden.neurons().get(0), decorator.neurons().get(0));
        assertSame(hidden, decorator.delegate());
    }
}
