package com.example.neuralnetwork.activation;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class ReLUActivationTest {

    private final ReLUActivation relu = new ReLUActivation();

    // ---- valeur nulle ----
    @Test
    void zeroMapsToZero() {
        assertEquals(0.0, relu.apply(0.0), 1e-12);
    }

    // ---- valeurs positives ----
    @Test
    void positiveValuesPassThrough() {
        assertEquals(1.0, relu.apply(1.0), 1e-12);
        assertEquals(3.7, relu.apply(3.7), 1e-12);
        assertEquals(1000.0, relu.apply(1000.0), 1e-12);
        assertEquals(Double.MAX_VALUE, relu.apply(Double.MAX_VALUE), 0.0);
    }

    // ---- valeurs negatives ----
    @Test
    void negativeValuesAreClampedToZero() {
        assertEquals(0.0, relu.apply(-1.0), 1e-12);
        assertEquals(0.0, relu.apply(-0.0001), 1e-12);
        assertEquals(0.0, relu.apply(-1000.0), 1e-12);
        assertEquals(0.0, relu.apply(-Double.MAX_VALUE), 0.0);
    }

    // ---- max(0, x) ----
    @Test
    void equalsMaxZeroX() {
        for (double x : new double[]{-10.0, -1.0, -0.5, 0.0, 0.5, 1.0, 10.0}) {
            assertEquals(Math.max(0.0, x), relu.apply(x), 1e-12);
        }
    }

    // ---- cas limites ----
    @Test
    void outputNeverNegative() {
        double[] inputs = {-1000.0, -1.0, -0.0, 0.0, 1.0, 1000.0};
        for (double x : inputs) {
            assertTrue(relu.apply(x) >= 0.0);
        }
    }

    @Test
    void handlesNegativeZero() {
        assertEquals(0.0, relu.apply(-0.0), 0.0);
    }
}
