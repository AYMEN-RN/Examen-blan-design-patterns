package com.example.neuralnetwork.activation;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class SigmoidActivationTest {

    private final SigmoidActivation sigmoid = new SigmoidActivation();

    // ---- valeur nulle ----
    @Test
    void zeroMapsToHalf() {
        assertEquals(0.5, sigmoid.apply(0.0), 1e-12);
    }

    // ---- valeurs positives ----
    @Test
    void positiveValuesAreAboveHalf() {
        assertTrue(sigmoid.apply(1.0) > 0.5);
        assertTrue(sigmoid.apply(10.0) > 0.5);
        assertEquals(1.0 / (1.0 + Math.exp(-1.0)), sigmoid.apply(1.0), 1e-12);
        assertEquals(1.0 / (1.0 + Math.exp(-2.0)), sigmoid.apply(2.0), 1e-12);
    }

    // ---- valeurs negatives ----
    @Test
    void negativeValuesAreBelowHalf() {
        assertTrue(sigmoid.apply(-1.0) < 0.5);
        assertTrue(sigmoid.apply(-10.0) < 0.5);
        assertEquals(1.0 / (1.0 + Math.exp(1.0)), sigmoid.apply(-1.0), 1e-12);
    }

    // ---- borne [0,1] ----
    @Test
    void outputAlwaysWithinUnitInterval() {
        double[] inputs = {-1000.0, -100.0, -10.0, -1.0, 0.0, 1.0, 10.0, 100.0, 1000.0};
        for (double x : inputs) {
            double y = sigmoid.apply(x);
            assertTrue(y >= 0.0 && y <= 1.0, "hors [0,1] pour x=" + x + " : " + y);
            assertFalse(Double.isNaN(y), "NaN pour x=" + x);
            assertFalse(Double.isInfinite(y), "infini pour x=" + x);
        }
    }

    // ---- cas limites ----
    @Test
    void saturatesAtExtremes() {
        assertEquals(1.0, sigmoid.apply(1000.0), 1e-9);
        assertEquals(0.0, sigmoid.apply(-1000.0), 1e-9);
    }

    @Test
    void noOverflowForHugeArguments() {
        assertDoesNotThrow(() -> sigmoid.apply(Double.MAX_VALUE));
        assertDoesNotThrow(() -> sigmoid.apply(-Double.MAX_VALUE));
        assertEquals(1.0, sigmoid.apply(Double.MAX_VALUE), 1e-12);
        assertEquals(0.0, sigmoid.apply(-Double.MAX_VALUE), 1e-12);
    }

    @Test
    void numericalStabilityMatchesNaiveForModerateValues() {
        for (double x : new double[]{-5.0, -1.0, -0.001, 0.0, 0.001, 1.0, 5.0}) {
            double naive = 1.0 / (1.0 + Math.exp(-x));
            assertEquals(naive, sigmoid.apply(x), 1e-12);
        }
    }

    @Test
    void symmetrySigmoidOfMinusXEqualsOneMinusSigmoidX() {
        for (double x : new double[]{0.3, 1.0, 2.5, 10.0}) {
            assertEquals(1.0 - sigmoid.apply(x), sigmoid.apply(-x), 1e-12);
        }
    }

    @Test
    void monotonicallyIncreasing() {
        double previous = sigmoid.apply(-10.0);
        for (double x = -9.0; x <= 10.0; x += 0.5) {
            double current = sigmoid.apply(x);
            assertTrue(current >= previous, "non monotone en " + x);
            previous = current;
        }
    }
}
