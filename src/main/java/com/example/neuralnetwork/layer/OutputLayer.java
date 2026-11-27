package com.example.neuralnetwork.layer;

import com.example.neuralnetwork.activation.ActivationFunction;

/**
 * Couche de sortie : neurones entierement connectes a la couche precedente,
 * somme ponderee + biais + activation. Ses sorties sont le resultat du reseau.
 */
public class OutputLayer extends AbstractLayer {

    public OutputLayer(String name, int size) {
        super(name, size, defaultActivation());
    }

    public OutputLayer(String name, int size, ActivationFunction activation) {
        super(name, size, activation);
    }
}
