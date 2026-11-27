package com.example.neuralnetwork.activation;

import com.example.neuralnetwork.neuron.Neuron;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Pattern Adapter : une ancienne {@link LegacyActivation} incompatible est
 * utilisee dans le systeme actuel via {@link LegacyActivationAdapter}, sans
 * modifier son code original.
 */
class LegacyActivationAdapterTest {

    // ---- incompatibilite d'origine ----
    @Test
    void legacyInterfaceIsIncompatibleWithModernInterface() {
        assertFalse(ActivationFunction.class.isAssignableFrom(LegacyActivation.class),
                "LegacyActivation ne doit PAS etre un ActivationFunction");
    }

    @Test
    void adapterImplementsModernInterface() {
        ActivationFunction adapted = new LegacyActivationAdapter(new LegacyStepActivation());
        assertInstanceOf(ActivationFunction.class, adapted);
    }

    // ---- ancienne implementation legacy non modifiee ----
    @Test
    void legacyStepActivationKeepsItsOwnSignature() {
        LegacyActivation legacy = new LegacyStepActivation();
        // signature legacy : float activate(float)
        assertEquals(1.0f, legacy.activate(0.0f), 0.0f);
        assertEquals(1.0f, legacy.activate(3.5f), 0.0f);
        assertEquals(0.0f, legacy.activate(-3.5f), 0.0f);
    }

    // ---- adaptation + resultats numeriques ----
    @Test
    void adaptsLegacyStepToModernContract() {
        ActivationFunction activation = new LegacyActivationAdapter(new LegacyStepActivation());

        assertEquals(1.0, activation.apply(0.0), 1e-12);   // x>=0 -> 1
        assertEquals(1.0, activation.apply(5.0), 1e-12);
        assertEquals(0.0, activation.apply(-0.001), 1e-12);
        assertEquals(0.0, activation.apply(-5.0), 1e-12);
    }

    @Test
    void numericResultsArePreservedThroughAdapter() {
        // legacy de test (non modifie) : multiplie par 2 en float
        LegacyActivation timesTwo = input -> input * 2.0f;
        ActivationFunction activation = new LegacyActivationAdapter(timesTwo);

        assertEquals(0.0, activation.apply(0.0), 1e-6);
        assertEquals(6.0, activation.apply(3.0), 1e-6);    // 3*2
        assertEquals(-8.0, activation.apply(-4.0), 1e-6);  // -4*2
        assertEquals(2.5, activation.apply(1.25), 1e-5);   // 1.25*2 (float)
    }

    @Test
    void convertsDoubleToFloatOnInputAndFloatToDoubleOnOutput() {
        // capture l'argument recu par le legacy pour verifier la conversion double->float
        float[] captured = new float[1];
        LegacyActivation capturing = input -> { captured[0] = input; return 1.0f; };
        new LegacyActivationAdapter(capturing).apply(0.123456789012345);

        assertEquals((float) 0.123456789012345, captured[0], 0.0f);
    }

    @Test
    void delegatesExactlyOncePerApply() {
        int[] calls = {0};
        LegacyActivation counting = input -> { calls[0]++; return input; };
        ActivationFunction activation = new LegacyActivationAdapter(counting);

        activation.apply(1.0);
        activation.apply(2.0);
        assertEquals(2, calls[0]);
    }

    @Test
    void exposesUnderlyingLegacy() {
        LegacyActivation legacy = new LegacyStepActivation();
        LegacyActivationAdapter adapter = new LegacyActivationAdapter(legacy);
        assertSame(legacy, adapter.legacy());
    }

    @Test
    void rejectsNullLegacy() {
        assertThrows(NullPointerException.class, () -> new LegacyActivationAdapter(null));
    }

    // ---- integration avec Neuron ----
    @Test
    void adapterWorksInsideNeuronPropagation() {
        Neuron source = new Neuron("s");
        Neuron neuron = new Neuron("n", 0.0, new IdentityActivation());
        source.setOutput(2.0);

        // connexion source->neuron poids 0.5 : S = 2*0.5 + 0 = 1.0
        var connection = new com.example.neuralnetwork.connection.Connection(source, neuron, 0.5);
        assertEquals(0.5, connection.weight(), 1e-9);

        // bascule la strategie du neurone vers l'ancienne activation adaptee
        neuron.setActivation(new LegacyActivationAdapter(new LegacyStepActivation()));
        neuron.propagate();

        // S=1.0 >= 0 -> step legacy -> 1.0
        assertEquals(1.0, neuron.output(), 1e-9);
    }

    @Test
    void adapterInsideNeuronOnNegativeWeightedSum() {
        Neuron source = new Neuron("s");
        Neuron neuron = new Neuron("n", -5.0, new LegacyActivationAdapter(new LegacyStepActivation()));
        source.setOutput(1.0);
        new com.example.neuralnetwork.connection.Connection(source, neuron, 0.5); // S = 0.5 - 5 = -4.5

        neuron.propagate();
        assertEquals(0.0, neuron.output(), 1e-9); // -4.5 < 0 -> 0
    }

    // ---- les autres strategies ne sont pas affectees ----
    @Test
    void existingStrategiesStillWorkAlongsideAdapter() {
        double x = 1.5;
        assertEquals(x, new IdentityActivation().apply(x), 1e-9);
        assertEquals(1.0 / (1.0 + Math.exp(-x)), new SigmoidActivation().apply(x), 1e-9);
        assertEquals(Math.max(0.0, x), new ReLUActivation().apply(x), 1e-9);

        // l'adapter legacy coexiste
        assertEquals(1.0, new LegacyActivationAdapter(new LegacyStepActivation()).apply(x), 1e-9);
    }
}
