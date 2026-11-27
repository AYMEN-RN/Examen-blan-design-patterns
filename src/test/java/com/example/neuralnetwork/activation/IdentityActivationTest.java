package com.example.neuralnetwork.activation;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class IdentityActivationTest {

    private final IdentityActivation activation = new IdentityActivation();

    @Test
    void returnsInputUnchanged() {
        assertEquals(0.0, activation.apply(0.0), 1e-9);
        assertEquals(1.0, activation.apply(1.0), 1e-9);
        assertEquals(-3.5, activation.apply(-3.5), 1e-9);
        assertEquals(123.456, activation.apply(123.456), 1e-9);
    }
}
