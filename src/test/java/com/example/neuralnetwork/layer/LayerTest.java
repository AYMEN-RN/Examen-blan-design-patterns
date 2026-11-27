package com.example.neuralnetwork.layer;

import com.example.neuralnetwork.connection.Connection;
import com.example.neuralnetwork.exception.InvalidInputException;
import com.example.neuralnetwork.neuron.Neuron;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class LayerTest {

    @Test
    void inputLayerSetsAndForwardsRawInputs() {
        InputLayer input = new InputLayer("input", 3);
        input.setInputs(new double[]{1.0, 2.0, 3.0});
        double[] out = input.forward();
        assertArrayEquals(new double[]{1.0, 2.0, 3.0}, out, 1e-9);
        assertEquals(3, input.size());
        assertEquals("input", input.name());
    }

    @Test
    void inputLayerRejectsWrongDimension() {
        InputLayer input = new InputLayer("input", 2);
        assertThrows(InvalidInputException.class, () -> input.setInputs(new double[]{1.0}));
        assertThrows(InvalidInputException.class, () -> input.setInputs(new double[]{1.0, 2.0, 3.0}));
        assertThrows(NullPointerException.class, () -> input.setInputs(null));
    }

    @Test
    void inputLayerRejectsNonFiniteValues() {
        InputLayer input = new InputLayer("input", 2);
        assertThrows(InvalidInputException.class, () -> input.setInputs(new double[]{1.0, Double.NaN}));
        assertThrows(InvalidInputException.class, () -> input.setInputs(new double[]{Double.POSITIVE_INFINITY, 1.0}));
    }

    @Test
    void hiddenLayerPropagatesWeightedSums() {
        InputLayer input = new InputLayer("in", 2);
        HiddenLayer hidden = new HiddenLayer("hidden", 1);
        // cabler entree -> cache manuellement
        Neuron h = hidden.neurons().get(0);
        new Connection(input.neurons().get(0), h, 0.5);
        new Connection(input.neurons().get(1), h, 0.5);

        input.setInputs(new double[]{1.0, 1.0});
        input.forward();
        double[] out = hidden.forward();
        // S = 1*0.5 + 1*0.5 + b0 = 1.0
        assertArrayEquals(new double[]{1.0}, out, 1e-9);
    }

    @Test
    void layerTypeNames() {
        assertInstanceOf(Layer.class, new InputLayer("i", 1));
        assertInstanceOf(Layer.class, new HiddenLayer("h", 1));
        assertInstanceOf(Layer.class, new OutputLayer("o", 1));
    }

    @Test
    void neuronsAreExposedReadOnlyAndSized() {
        HiddenLayer hidden = new HiddenLayer("h", 4);
        assertEquals(4, hidden.neurons().size());
        assertThrows(UnsupportedOperationException.class, () -> hidden.neurons().add(new Neuron("x")));
    }

    @Test
    void outputsReturnsCopy() {
        HiddenLayer hidden = new HiddenLayer("h", 2);
        hidden.neurons().get(0).setOutput(5.0);
        double[] out = hidden.outputs();
        assertEquals(5.0, out[0], 1e-9);
        out[0] = 999.0; // modifier la copie ne doit pas affecter la couche
        assertEquals(5.0, hidden.outputs()[0], 1e-9);
    }

    @Test
    void rejectsInvalidSize() {
        assertThrows(IllegalArgumentException.class, () -> new HiddenLayer("h", 0));
        assertThrows(IllegalArgumentException.class, () -> new InputLayer("i", -1));
    }
}
