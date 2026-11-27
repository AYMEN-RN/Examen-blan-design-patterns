package com.example.neuralnetwork.layer;

import com.example.neuralnetwork.exception.InvalidInputException;

import java.util.Objects;

/**
 * Couche d'entree.
 *
 * <p>Les neurones de cette couche n'ont pas de connexions entrantes : leur
 * sortie est la valeur d'entree fournie (<b>pass-through</b>, sans activation
 * ni biais). La propagation reelle commence a la premiere couche ponderee.
 */
public class InputLayer extends AbstractLayer {

    public InputLayer(String name, int size) {
        super(name, size, defaultActivation());
    }

    /**
     * Fixe les entrees externes du reseau.
     *
     * @param inputs tableau de taille {@link #size()}, valeurs finies
     * @throws InvalidInputException si null, mauvaise taille, ou valeur non finie
     */
    public void setInputs(double[] inputs) {
        Objects.requireNonNull(inputs, "inputs ne peut pas etre null");
        if (inputs.length != size()) {
            throw new InvalidInputException(
                    "Dimension d'entree invalide : " + inputs.length + " (attendu " + size() + ")");
        }
        for (int i = 0; i < inputs.length; i++) {
            double value = inputs[i];
            if (Double.isNaN(value) || Double.isInfinite(value)) {
                throw new InvalidInputException("Entree non finie a l'index " + i + " : " + value);
            }
            neurons().get(i).setOutput(value);
        }
    }

    /**
     * Couche d'entree : aucune activation, on renvoie simplement les entrees.
     *
     * @return sorties courantes (= entrees fournies)
     */
    @Override
    public double[] forward() {
        return outputs();
    }
}
